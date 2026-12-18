"""CPU calibration for the mini init container and read-only serving process."""

import gc
import json
import logging
import math
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Callable

from qdrant_middleware.inprocess.bootstrap import _write_atomic, model_path
from qdrant_middleware.inprocess.profile import (
    MINI_BATCH_SIZE,
    MINI_DENSE_REVISION,
    MINI_MAX_THREADS,
    MINI_RERANKER_DIR,
    MINI_RERANKER_REVISION,
)

log = logging.getLogger(__name__)
CACHE = ".mini-autotune.json"


@dataclass(frozen=True)
class Tuning:
    """Independent ONNX thread counts and maximum texts per inference."""

    dense_threads: int
    rerank_threads: int
    dense_batch: int = MINI_BATCH_SIZE
    rerank_batch: int = 1


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def _resources(cap: int, root: Path = Path("/sys/fs/cgroup")) -> tuple[int, int]:
    """Intersect process affinity and host RAM with cgroup v1 or v2 limits."""
    # Two resident ORT pools must share the 100-task limit with the API.
    cpus = min(
        MINI_MAX_THREADS,
        cap,
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1,
    )
    quota = _read(root / "cpu.max").split() or [
        _read(root / "cpu/cpu.cfs_quota_us"),
        _read(root / "cpu/cpu.cfs_period_us"),
    ]
    if len(quota) == 2 and all(v.isdigit() and int(v) > 0 for v in quota):
        cpus = min(cpus, max(1, int(quota[0]) // int(quota[1])))
    ram = 0
    if hasattr(os, "sysconf"):
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    limit = _read(root / "memory.max") or _read(root / "memory/memory.limit_in_bytes")
    if limit.isdigit():
        ram = min(ram, int(limit))
    return cpus, ram // (1024**2)


def _fingerprint(mode: str, cpus: int, ram: int) -> dict:
    cpu = next(
        (
            line
            for line in _read(Path("/proc/cpuinfo")).splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    return dict(
        schema=1,
        mode=mode,
        cpu=cpu,
        cpus=cpus,
        ram_mib=ram,
        dense=MINI_DENSE_REVISION,
        reranker=MINI_RERANKER_REVISION,
        runtime=version("onnxruntime"),
        fastembed=version("fastembed"),
        tokenizer=version("tokenizers"),
    )


def _measure(
    factory: Callable,
    threads: list[int],
    batches: list[int],
    texts: list[str],
    repeats: int,
    ram: int,
) -> tuple[int, int]:
    """Compare warmed throughput against singleton outputs with memory headroom."""
    import resource

    best = math.inf
    choice = (min(threads), 1)
    reference = None

    def sample(run, batch):
        return [
            row
            for start in range(0, len(texts), batch)
            for row in run(texts[start : start + batch])
        ]

    for count in threads:
        run = factory(count)
        try:
            if reference is None:
                reference = sample(run, 1)
            for batch in batches:
                try:
                    actual = sample(run, batch)
                    if (
                        len(actual) != len(texts)
                        or len(reference) != len(texts)
                        or any(
                            len(row) != len(ref)
                            or any(
                                not math.isclose(x, y, abs_tol=1e-4, rel_tol=1e-4)
                                or not math.isfinite(x)
                                for x, y in zip(row, ref)
                            )
                            for row, ref in zip(actual, reference)
                        )
                    ):
                        log.warning("Rejected inconsistent output at batch %d", batch)
                        continue
                    elapsed = []
                    for _ in range(repeats):
                        start = time.perf_counter()
                        sample(run, batch)
                        elapsed.append(time.perf_counter() - start)
                    seconds = statistics.median(elapsed)
                    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                    log.info(
                        "threads=%d batch=%d %.1f ms/item peak=%.0f MiB",
                        count,
                        batch,
                        1000 * seconds / len(texts),
                        peak,
                    )
                    if peak > ram * 0.70:
                        return choice
                    if seconds < best * 0.95:
                        best, choice = seconds, (count, batch)
                except Exception:
                    if batch == 1:
                        raise
                    log.warning("Skipping failed mini batch %d", batch, exc_info=True)
        finally:
            del run
            gc.collect()
    if not math.isfinite(best):
        raise ValueError("No valid mini calibration result")
    return choice


def _benchmark(
    root: Path,
    threads: list[int],
    dense: list[int],
    rerank: list[int],
    repeats: int,
    ram: int,
) -> Tuning:
    from qdrant_middleware.inprocess.client import (
        InProcessEmbedder,
        _default_model_factory,
        _load_reranker,
    )

    def dense_factory(n):
        model = _default_model_factory(model_path(root), n)
        return lambda block: InProcessEmbedder._embed_block(model, block)

    def rerank_factory(n):
        path = model_path(root / MINI_RERANKER_DIR, MINI_RERANKER_REVISION)
        score = _load_reranker(path, n)
        return lambda block: [[v] for v in score("How do I restore a backup?", block)]

    texts = [
        "Restore the database from a recent backup. " * 12,
        "Controlla la data del documento. " * 8,
    ]
    log.info("Calibrating mini dense model")
    dt, db = _measure(dense_factory, threads, dense, texts, repeats, ram)
    log.info("Calibrating mini reranker")
    rt, rb = _measure(
        rerank_factory,
        threads,
        rerank,
        texts + ["Save the file. " * 15, "Use the restore command. " * 18],
        repeats,
        ram,
    )
    return Tuning(dt, rt, db, rb)


def resolve_tuning(root: Path, cap: int, *, prepare: bool = False) -> Tuning:
    """Reuse only matching, bounded decisions. Only init can measure or write."""
    mode = os.getenv("SMART_EMBEDDER_AUTOTUNE", "off").strip().lower()
    if mode == "off":
        return Tuning(cap, cap)
    if mode not in ("quick", "full"):
        raise ValueError("SMART_EMBEDDER_AUTOTUNE must be off, quick or full")
    cpus, ram = _resources(cap)
    fallback = Tuning(cpus, cpus)
    available = next(
        (
            int(line.split()[1]) // 1024
            for line in _read(Path("/proc/meminfo")).splitlines()
            if line.startswith("MemAvailable:")
        ),
        ram,
    )
    if min(ram, available) < 3072:
        log.warning("Skipping mini calibration below 3 GiB available")
        return fallback
    threads = sorted({max(1, cpus // 2), cpus} | ({1} if mode == "full" else set()))
    dense = [1, 2] if ram >= 4096 else [1]
    rerank = [1, 2, 4] if ram >= 4096 else [1, 2]
    path = root / CACHE
    fingerprint = _fingerprint(mode, cpus, ram)
    force = os.getenv("SMART_EMBEDDER_AUTOTUNE_FORCE", "").lower() == "true"
    if not (prepare and force):
        try:
            data = json.loads(_read(path))
            if data["fingerprint"] == fingerprint:
                result = Tuning(**data["settings"])
                if all(
                    type(x) is int and x in allowed
                    for x, allowed in zip(
                        asdict(result).values(), (threads, threads, dense, rerank)
                    )
                ):
                    log.info("Using cached mini calibration %s", result)
                    return result
        except (ValueError, TypeError, KeyError):
            pass
    if not prepare:
        log.warning("No compatible mini calibration, using singleton batches")
        return fallback
    try:
        log.info("Mini autotune %s: %d CPUs, %d MiB", mode, cpus, ram)
        result = _benchmark(
            root, threads, dense, rerank, 3 if mode == "full" else 1, ram
        )
        _write_atomic(
            path, json.dumps(dict(fingerprint=fingerprint, settings=asdict(result)))
        )
        log.info("Selected mini calibration %s", result)
        return result
    except Exception:
        log.exception("Mini calibration failed, using singleton batches")
        path.unlink(missing_ok=True)
        return fallback
