"""Length-batched BGE CPU scoring and offline runtime selection."""

import logging
import math
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from model_revisions import MODEL_REVISIONS

MODEL = "BAAI/bge-reranker-v2-m3"


def sigmoid(value):
    """Normalize a finite logit without overflow."""
    tail = math.exp(-abs(value))
    return (1 if value >= 0 else tail) / (1 + tail)


def batches(rows, size):
    """Group similar lengths while retaining the original score indices."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    # The short-pair calibration cannot establish capacity for long attention.
    start = 0
    while start < len(order):
        stop = min(start + size, len(order))
        while stop > start + 1 and len(rows[order[stop - 1]]["input_ids"]) > 512:
            stop -= 1
        yield order[start:stop]
        start = stop


def encode(tokenizer, pairs, limit):
    """Match FlagReranker's query cap and XLM-R pair layout."""
    queries, passages = zip(*pairs)
    q = tokenizer(
        list(queries),
        add_special_tokens=False,
        truncation=True,
        max_length=limit * 3 // 4,
    )["input_ids"]
    p = tokenizer(
        list(passages), add_special_tokens=False, truncation=True, max_length=limit
    )["input_ids"]
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    rows = []
    for query, passage in zip(q, p):
        ids = [bos, *query, eos, eos, *passage[: max(0, limit - len(query) - 4)], eos]
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    return rows


def score(model, rows, size, session=None, deadline=None):
    """Run each microbatch once and restore input order."""
    import torch

    scores = [0.0] * len(rows)
    for indices in batches(rows, size):
        if deadline is not None:
            deadline.check()
        data = model.tokenizer.pad(
            [rows[i] for i in indices],
            padding=True,
            return_tensors="np" if session else "pt",
        )
        if session is None:
            with torch.inference_mode():
                values = model.model(**data).logits.flatten().float().tolist()
        else:
            values = session.run(None, dict(data))[0].reshape(-1).tolist()
        if len(values) != len(indices) or not all(map(math.isfinite, values)):
            raise ValueError("Invalid BGE reranker logits")
        for i, value in zip(indices, values):
            scores[i] = value
    return scores


def acceptable(reference, values):
    """Reject score drift and ranking inversions, including on translated pairs."""
    return (
        len(values) == len(reference)
        and all(abs(x - y) <= 0.1 for x, y in zip(reference, values))
        and sorted(range(len(values)), key=values.__getitem__)
        == sorted(range(len(reference)), key=reference.__getitem__)
    )


def open_session(directory, runtime, threads):
    """Load only the selected local CPU graph."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(directory / (runtime + ".onnx")),
        options,
        providers=["CPUExecutionProvider"],
    )


def export_graphs(model, directory):
    """Build FP32 and dynamically quantized external-data graphs in staging."""
    import onnx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class Logits(torch.nn.Module):
        """Export only the sequence classification logits."""

        def forward(self, input_ids, attention_mask):
            """Compute scores for dynamic batch and sequence lengths."""
            return self.encoder(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits

    wrapper = Logits()
    wrapper.encoder = model.model
    wrapper.eval()
    ids = torch.full((2, 16), 5, dtype=torch.long)
    shape = {
        0: torch.export.Dim("batch", max=512),
        1: torch.export.Dim("tokens", max=8192),
    }
    fp = directory / "onnx-fp32.onnx"
    torch.onnx.export(
        wrapper,
        (ids, torch.ones_like(ids)),
        str(fp),
        dynamo=True,
        input_names=["input_ids", "attention_mask"],
        dynamic_shapes=(shape, shape),
        external_data=True,
        opset_version=18,
    )
    # Dynamo can leave stale intermediate shapes for dynamic broadcast nodes.
    graph = onnx.load(fp, load_external_data=False)
    del graph.graph.value_info[:]
    onnx.save(graph, fp)
    yield "onnx-fp32"
    quantize_dynamic(
        str(fp),
        str(directory / "onnx-int8.onnx"),
        weight_type=QuantType.QInt8,
        use_external_data_format=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    yield "onnx-int8"


def calibrate(config, threads, deadline, results):
    """Benchmark a fixed multilingual workload independently of embedding batches."""
    import torch
    from FlagEmbedding import FlagReranker
    from huggingface_hub import snapshot_download

    torch.set_num_threads(threads)
    path = snapshot_download(
        repo_id=MODEL, revision=MODEL_REVISIONS[MODEL], local_files_only=True
    )
    model = FlagReranker(path, devices=["cpu"], use_fp16=False)
    model.model.eval()
    pairs = [
        ["capitale italiana", "Roma è la capitale d'Italia."],
        ["capitale italiana", "La cucina regionale italiana. " * 5],
        ["search documents", "Rank passages by semantic similarity. " * 9],
        ["search documents", "A guide to planting roses. " * 17],
        ["Wasser", "Wasser gefriert bei null Grad."],
        ["Wasser", "Ein Buch über Musik. " * 8],
        ["planète rouge", "Mars est la planète rouge. " * 15],
        ["planète rouge", "Paris est en France. " * 28],
    ]
    rows = encode(model.tokenizer, pairs, 8192)
    reference = score(model, rows, 1)
    best = {}
    fastest = math.inf

    def measure(runtime, session):
        nonlocal best, fastest
        previous = best, fastest
        for size in (4, 2, 8, 1):
            samples = []
            for _ in range(3):
                if time.monotonic() >= deadline:
                    if session is not None:
                        best, fastest = previous
                    return
                start = time.monotonic()
                values = score(model, rows, size, session)
                if not acceptable(reference, values):
                    # A different request length can produce any smaller batch.
                    best, fastest = previous
                    results.append(
                        dict(
                            stage="rerank",
                            runtime=runtime,
                            batch_size=size,
                            quality_pass=False,
                        )
                    )
                    logging.warning("Rejected %s reranker score drift", runtime)
                    return
                samples.append(time.monotonic() - start)
            elapsed = statistics.median(samples)
            results.append(
                dict(
                    stage="rerank",
                    runtime=runtime,
                    batch_size=size,
                    quality_pass=True,
                    seconds=elapsed,
                )
            )
            if elapsed < fastest * 0.95:
                fastest = elapsed
                best = dict(rerank_runtime=runtime, rerank_batch_size=size)

    measure("torch", None)
    if config.mode != "full" or not best or time.monotonic() >= deadline:
        return best
    torch_best = best.copy()
    root = Path(config.profile_path).parent
    try:
        with TemporaryDirectory(dir=root, prefix="stage-") as tmp:
            directory = Path(tmp)
            for runtime in export_graphs(model, directory):
                if time.monotonic() >= deadline:
                    break
                measure(runtime, open_session(directory, runtime, threads))
                if time.monotonic() >= deadline:
                    break
            if best["rerank_runtime"] != "torch":
                target = root / directory.name.replace("stage-", "bge-", 1)
                directory.rename(target)
                best["rerank_directory"] = target.name
    except Exception:
        logging.exception("ONNX calibration failed, retaining PyTorch")
        return torch_best
    return best
