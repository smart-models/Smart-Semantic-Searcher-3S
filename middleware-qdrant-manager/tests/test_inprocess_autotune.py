"""Mini CPU calibration, cache guards and hardware limits without model downloads."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qdrant_middleware.inprocess import autotune as tune


@pytest.mark.parametrize("v2", [False, True])
def test_effective_budget_intersects_container_affinity_and_operator_limits(
    monkeypatch, tmp_path, v2
):
    monkeypatch.setattr(
        tune.os, "sched_getaffinity", lambda _: set(range(8)), raising=False
    )
    monkeypatch.setattr(
        tune.os,
        "sysconf",
        lambda name: {"SC_PHYS_PAGES": 2**22, "SC_PAGE_SIZE": 4096}[name],
        raising=False,
    )
    files = (
        {"cpu.max": "350000 100000", "memory.max": str(4 * 2**30)}
        if v2
        else {
            "cpu/cpu.cfs_quota_us": "350000",
            "cpu/cpu.cfs_period_us": "100000",
            "memory/memory.limit_in_bytes": str(4 * 2**30),
        }
    )
    for name, value in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(value)
    assert tune._resources(16, tmp_path) == (3, 4096)
    assert tune._resources(2, tmp_path) == (2, 4096)


@pytest.fixture
def bench(monkeypatch):
    """Simulate a four-core machine with independent tuned winners."""
    monkeypatch.setenv("SMART_EMBEDDER_AUTOTUNE", "quick")
    monkeypatch.delenv("SMART_EMBEDDER_AUTOTUNE_FORCE", raising=False)
    monkeypatch.setattr(tune, "_resources", lambda cap: (cap, 4096))
    monkeypatch.setattr(tune, "version", lambda _: "test")
    monkeypatch.setattr(
        tune,
        "_read",
        lambda path: (
            path.read_text() if path.name == tune.CACHE and path.exists() else ""
        ),
    )
    benchmark = Mock(return_value=tune.Tuning(4, 2, 2, 4))
    monkeypatch.setattr(tune, "_benchmark", benchmark)
    return benchmark


def test_cache_is_read_only_in_serving_and_respects_force(bench, tmp_path, monkeypatch):
    path = tmp_path / tune.CACHE
    assert tune.resolve_tuning(tmp_path, 4) == tune.Tuning(4, 4)
    assert not path.exists()
    assert tune.resolve_tuning(tmp_path, 4, prepare=True) == bench.return_value
    bench.assert_called_once_with(tmp_path, [2, 4], [1, 2], [1, 2, 4], 1, 4096)
    assert tune.resolve_tuning(tmp_path, 4) == bench.return_value
    assert tune.resolve_tuning(tmp_path, 4, prepare=True) == bench.return_value
    assert bench.call_count == 1
    assert tune.resolve_tuning(tmp_path, 2) == tune.Tuning(2, 2)
    monkeypatch.setenv("SMART_EMBEDDER_AUTOTUNE_FORCE", "true")
    tune.resolve_tuning(tmp_path, 4, prepare=True)
    assert bench.call_count == 2
    monkeypatch.setenv("SMART_EMBEDDER_AUTOTUNE", "off")
    assert tune.resolve_tuning(tmp_path, 4, prepare=True) == tune.Tuning(4, 4)
    assert bench.call_count == 2


def test_rejects_stale_invalid_and_oversized_cache(bench, tmp_path, monkeypatch):
    tune.resolve_tuning(tmp_path, 4, prepare=True)
    path = tmp_path / tune.CACHE
    data = json.loads(path.read_text())
    for bad in [999, True, 2.0, -1]:
        data["settings"]["dense_batch"] = bad
        path.write_text(json.dumps(data))
        assert tune.resolve_tuning(tmp_path, 4) == tune.Tuning(4, 4)
    path.write_text("{")
    assert tune.resolve_tuning(tmp_path, 4) == tune.Tuning(4, 4)
    monkeypatch.setenv("SMART_EMBEDDER_AUTOTUNE", "full")
    tune.resolve_tuning(tmp_path, 4, prepare=True)
    bench.assert_called_with(tmp_path, [1, 2, 4], [1, 2], [1, 2, 4], 3, 4096)
    monkeypatch.setattr(tune, "MINI_RERANKER_REVISION", "new")
    assert tune.resolve_tuning(tmp_path, 4) == tune.Tuning(4, 4)


def test_limited_ram_and_calibration_failure_use_singletons(
    bench, tmp_path, monkeypatch
):
    monkeypatch.setattr(tune, "_resources", lambda cap: (2, 2048))
    assert tune.resolve_tuning(tmp_path, 4, prepare=True) == tune.Tuning(2, 2)
    bench.assert_not_called()
    monkeypatch.setattr(tune, "_resources", lambda cap: (2, 3072))
    bench.side_effect = RuntimeError("measurement failed")
    assert tune.resolve_tuning(tmp_path, 4, prepare=True) == tune.Tuning(2, 2)
    bench.assert_called_once_with(tmp_path, [1, 2], [1], [1, 2], 1, 3072)
    assert not (tmp_path / tune.CACHE).exists()


@pytest.mark.parametrize(
    "wrong,peak,winner", [(False, 900, 2), (True, 900, 1), (False, 3200, 1)]
)
def test_fast_batch_must_pass_quality_and_memory_checks(
    monkeypatch, wrong, peak, winner
):
    usage = SimpleNamespace(ru_maxrss=peak * 1024)
    monkeypatch.setitem(
        sys.modules,
        "resource",
        SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _: usage),
    )
    clock = iter([0, 2, 3, 4])
    monkeypatch.setattr(tune.time, "perf_counter", lambda: next(clock))

    def run(block):
        return [[0.5 if wrong and len(block) > 1 else 1.0] for _ in block]

    assert tune._measure(lambda n: run, [2], [1, 2], ["a", "b"], 1, 4096) == (2, winner)
