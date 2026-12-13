"""Calibrate and run length-aware BGE cross-encoder batches on CUDA."""

import math
import time

import basic_cpu_rerank as bge
import vram_budget
from basic_autotune import batch_size_for_tokens, select_best_candidate
from model_revisions import MODEL_REVISIONS


def forward(model, rows):
    """Score one padded microbatch, with no extra capacity probe."""
    import torch

    def compute():
        data = model.tokenizer.pad(rows, padding=True, return_tensors="pt")
        with torch.inference_mode():
            logits = model.model(**data.to("cuda")).logits
            return logits.flatten().float().tolist()

    values = vram_budget.run_guarded(
        compute,
        batch_items=len(rows),
        batch_tokens=len(rows) * max(len(row["input_ids"]) for row in rows),
        bytes_per_token=0,
        torch_module=torch,
    )
    if len(values) != len(rows) or not all(map(math.isfinite, values)):
        raise ValueError("Invalid BGE GPU reranker logits")
    return values


def score(model, rows, policy, deadline=None, on_halving=None):
    """Group by padded length, retry smaller batches and restore request order."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    scores = [0.0] * len(rows)
    start = 0
    ceiling = len(rows)
    while start < len(rows):
        if deadline is not None:
            deadline.check()
        length = len(rows[order[start]]["input_ids"])
        size = min(ceiling, batch_size_for_tokens(policy, length))
        stop = start + 1
        while stop < min(start + size, len(rows)):
            longest = len(rows[order[stop]]["input_ids"])
            if stop - start + 1 > batch_size_for_tokens(policy, longest):
                break
            stop += 1
        indices = order[start:stop]
        try:
            values = forward(model, [rows[i] for i in indices])
        except vram_budget.VramExhausted:
            if len(indices) == 1 or on_halving is None:
                raise
            on_halving()
            ceiling = len(indices) // 2
            continue
        for index, value in zip(indices, values):
            scores[index] = value
        start = stop
    return scores


def load_model():
    """Load the same pinned weights and precision as the serving process."""
    from FlagEmbedding import FlagReranker
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=bge.MODEL, revision=MODEL_REVISIONS[bge.MODEL], local_files_only=True
    )
    model = FlagReranker(path, devices=["cuda:0"], use_fp16=True)
    model.model.half().to("cuda").eval()
    return model


def calibrate(model, config, deadline, results):
    """Benchmark exact padded lengths while the embedding model is resident."""
    import torch

    full = config.mode == "full"
    limits = [(128, 32), (512, 16), (1024, 8), (2048, 4)]
    if full:
        limits.insert(1, (256, 32))
        limits.append((8192, 1))
    policy = []
    for length, maximum in limits:
        if time.monotonic() >= deadline:
            break
        rows = bge.encode(
            model.tokenizer,
            [["capital of Italy", text * length] for text in (" Rome", " Berlin")],
            length,
        )
        candidates = []
        size = 1
        while size <= maximum and time.monotonic() < deadline:
            batch = (rows * size)[:size]
            torch.cuda.reset_peak_memory_stats()
            try:
                if size == 1:
                    reference = [forward(model, [row])[0] for row in rows]
                values = forward(model, batch)
                durations = []
                for _ in range(3 if full else 2):
                    if time.monotonic() >= deadline:
                        break
                    start = time.perf_counter()
                    forward(model, batch)
                    durations.append(time.perf_counter() - start)
            except vram_budget.VramExhausted:
                results.append(
                    dict(
                        stage="rerank",
                        batch_size=size,
                        token_lengths=[length],
                        error="CUDA OOM",
                    )
                )
                break
            if len(durations) < 2:
                break
            free, total = torch.cuda.mem_get_info()
            peak = max(total - free, torch.cuda.max_memory_allocated())
            result = dict(
                stage="rerank",
                device="cuda",
                token_lengths=[length],
                batch_size=size,
                quality_pass=bge.acceptable((reference * size)[:size], values),
                peak_memory_bytes=peak,
                memory_limit_bytes=total,
                tokens_per_second_samples=[size * length / t for t in durations],
                p95_latency_ms=max(durations) * 1000,
            )
            results.append(result)
            candidates.append(result)
            if not result["quality_pass"] or peak > total * 0.8:
                break
            size *= 2
        best = select_best_candidate(
            candidates,
            objective=config.objective,
            max_memory_fraction=0.8,
            max_cv=0.08 if full else 0.15,
        )
        if best is None:
            break
        policy.append(dict(max_tokens=length, batch_size=best["batch_size"]))
    if policy and policy[-1]["max_tokens"] < 8192:
        policy.append(dict(max_tokens=8192, batch_size=1))
    return policy
