"""Tests for the in-process embedder of the mini profile."""

import asyncio
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from fastapi import HTTPException
from qdrant_client.models import Document

from isolated_python import run_isolated
from qdrant_middleware import __version__
from qdrant_middleware.core.config import Settings
from qdrant_middleware.inprocess import client as client_module
from qdrant_middleware.inprocess.bootstrap import marker_path, model_path
from qdrant_middleware.inprocess.client import InProcessEmbedder
from qdrant_middleware.inprocess.contract import build_mini_contract
from qdrant_middleware.inprocess.profile import (
    BM25_MODEL,
    BM25_OPTIONS,
    MINI_BATCH_SIZE,
    MINI_DENSE_DIMENSION,
    MINI_DENSE_MODEL,
    MINI_DENSE_REVISION,
    MINI_MAX_TOKENS,
    MINI_QUERY_PROMPT,
)

NOT_PREPARED = "model not prepared: run the middleware-init-mini container"


class FakeModel:
    """Dense model double that records calls, optionally sleeping or gating."""

    def __init__(self, *, dim: int = MINI_DENSE_DIMENSION, delay: float = 0.0):
        self.dim = dim
        self.delay = delay
        self.calls: list[list[str]] = []
        self.batch_sizes: list[int] = []
        self.active = 0
        self.max_active = 0
        self.first_call_started = threading.Event()
        self.release_first_call = threading.Event()
        self.gate_first_call = False
        self._lock = threading.Lock()

    def embed(self, texts, batch_size):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            index = len(self.calls)
            self.calls.append(list(texts))
            self.batch_sizes.append(batch_size)
        try:
            if index == 0:
                self.first_call_started.set()
                if self.gate_first_call:
                    assert self.release_first_call.wait(timeout=10)
            if self.delay:
                time.sleep(self.delay)
            return [[0.5] * self.dim for _ in texts]
        finally:
            with self._lock:
                self.active -= 1


def _settings(model_dir: Path) -> Settings:
    """Return isolated loopback settings pointing at ``model_dir``."""
    return Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
        RETRY_MAX_ATTEMPTS=1,
        RETRY_BASE_DELAY=0,
        EMBEDDING_BACKEND="inprocess",
        INPROCESS_MODEL_DIR=str(model_dir),
        INPROCESS_EMBED_THREADS=3,
    )


def _mark_prepared(model_dir: Path, revision: str = MINI_DENSE_REVISION) -> None:
    """Write the completion marker the embedder checks before loading."""
    marker = marker_path(model_dir)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(revision, encoding="utf-8")


async def _wait_ready(embedder: InProcessEmbedder, timeout: float = 5.0) -> None:
    """Wait until the background load has finished, successfully or not."""
    deadline = time.monotonic() + timeout
    while not embedder.ready and embedder.load_error is None:
        assert time.monotonic() < deadline, "load did not finish"
        await asyncio.sleep(0.01)


async def _ready_embedder(tmp_path: Path, fake: FakeModel) -> InProcessEmbedder:
    """Return a loaded embedder whose factory yields ``fake``."""
    _mark_prepared(tmp_path)
    embedder = InProcessEmbedder(_settings(tmp_path), model_factory=lambda p, t: fake)
    embedder.start_loading()
    await _wait_ready(embedder)
    assert embedder.ready, embedder.load_error
    return embedder


async def test_document_embedding_has_no_prompt_and_a_bm25_document(tmp_path):
    fake = FakeModel()
    embedder = await _ready_embedder(tmp_path, fake)

    results = await embedder.embed(["ciao mondo"])

    assert fake.calls[-1] == ["ciao mondo"]
    assert results[0].sparse == Document(
        text="ciao mondo", model="qdrant/bm25", options=dict(BM25_OPTIONS)
    )
    assert len(results[0].dense) == 1024
    assert all(isinstance(value, float) for value in results[0].dense)
    contract = build_mini_contract()
    assert results[0].contract_fingerprint == contract.fingerprint
    assert results[0].dense_model_name == MINI_DENSE_MODEL
    assert results[0].sparse_model_name == BM25_MODEL
    await embedder.close()


async def test_query_prompt_goes_to_the_dense_text_only(tmp_path):
    fake = FakeModel()
    embedder = await _ready_embedder(tmp_path, fake)

    results = await embedder.embed(["qual è la scadenza?"], input_type="query")

    assert fake.calls[-1] == [MINI_QUERY_PROMPT + "qual è la scadenza?"]
    assert results[0].sparse.text == "qual è la scadenza?"
    await embedder.close()


async def test_blocks_of_mini_batch_size_preserve_order(tmp_path):
    fake = FakeModel()
    embedder = await _ready_embedder(tmp_path, fake)
    texts = [f"t{i}" for i in range(5)]

    results = await embedder.embed(texts)

    assert [len(call) for call in fake.calls] == [2, 2, 1]
    assert [text for block in fake.calls for text in block] == texts
    assert [r.sparse.text for r in results] == texts
    assert set(fake.batch_sizes) == {MINI_BATCH_SIZE}
    await embedder.close()


async def test_embed_before_start_loading_is_503_embedder_loading(tmp_path):
    embedder = InProcessEmbedder(
        _settings(tmp_path), model_factory=lambda p, t: FakeModel()
    )

    assert embedder.ready is False
    with pytest.raises(HTTPException) as info:
        await embedder.embed(["x"])

    assert info.value.status_code == 503
    assert info.value.detail["code"] == "embedder_loading"
    assert info.value.detail["message"]


async def test_embed_while_loading_is_503_embedder_loading(tmp_path):
    _mark_prepared(tmp_path)
    release = threading.Event()

    def slow_factory(path, threads):
        assert release.wait(timeout=10)
        return FakeModel()

    embedder = InProcessEmbedder(_settings(tmp_path), model_factory=slow_factory)
    embedder.start_loading()
    await asyncio.sleep(0.05)

    try:
        assert embedder.ready is False
        assert embedder.load_error is None
        with pytest.raises(HTTPException) as info:
            await embedder.embed(["x"])
        assert info.value.status_code == 503
        assert info.value.detail["code"] == "embedder_loading"
    finally:
        release.set()
        await _wait_ready(embedder)
        await embedder.close()
    assert embedder.ready is False  # close drops the model


async def test_missing_marker_reports_model_not_prepared(tmp_path, caplog):
    calls = []
    embedder = InProcessEmbedder(
        _settings(tmp_path),
        model_factory=lambda p, t: calls.append((p, t)) or FakeModel(),
    )

    embedder.start_loading()
    await _wait_ready(embedder)

    assert embedder.ready is False
    assert embedder.load_error == NOT_PREPARED
    assert "middleware-init-mini" in embedder.load_error
    assert any(
        record.levelname == "WARNING" and record.getMessage() == NOT_PREPARED
        for record in caplog.records
    )
    assert calls == []
    with pytest.raises(HTTPException) as info:
        await embedder.embed(["x"])
    assert info.value.status_code == 503
    assert info.value.detail == {
        "code": "embedder_unavailable",
        "message": NOT_PREPARED,
    }


async def test_marker_with_other_revision_is_not_prepared(tmp_path):
    _mark_prepared(tmp_path, "0" * 40)
    embedder = InProcessEmbedder(
        _settings(tmp_path), model_factory=lambda p, t: FakeModel()
    )

    embedder.start_loading()
    await _wait_ready(embedder)

    assert embedder.ready is False
    assert embedder.load_error == NOT_PREPARED


async def test_factory_receives_model_path_and_threads(tmp_path):
    _mark_prepared(tmp_path)
    seen = []

    def factory(path, threads):
        seen.append((path, threads))
        return FakeModel()

    embedder = InProcessEmbedder(_settings(tmp_path), model_factory=factory)
    embedder.start_loading()
    await _wait_ready(embedder)

    assert seen == [(model_path(tmp_path), 3)]
    await embedder.close()


async def test_factory_exception_becomes_load_error(tmp_path):
    _mark_prepared(tmp_path)

    def factory(path, threads):
        raise RuntimeError("onnx exploded")

    embedder = InProcessEmbedder(_settings(tmp_path), model_factory=factory)
    embedder.start_loading()
    await _wait_ready(embedder)

    assert embedder.ready is False
    assert "onnx exploded" in embedder.load_error
    with pytest.raises(HTTPException) as info:
        await embedder.embed(["x"])
    assert info.value.status_code == 503
    assert info.value.detail["code"] == "embedder_unavailable"
    assert "onnx exploded" in info.value.detail["message"]


async def test_start_loading_is_idempotent(tmp_path):
    _mark_prepared(tmp_path)
    calls = []

    def factory(path, threads):
        calls.append(1)
        return FakeModel()

    embedder = InProcessEmbedder(_settings(tmp_path), model_factory=factory)
    embedder.start_loading()
    embedder.start_loading()
    await _wait_ready(embedder)
    embedder.start_loading()
    await asyncio.sleep(0.05)

    assert calls == [1]
    await embedder.close()


async def test_close_discards_a_load_that_finishes_afterwards(tmp_path):
    _mark_prepared(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def slow_factory(path, threads):
        started.set()
        assert release.wait(timeout=10)
        return FakeModel()

    embedder = InProcessEmbedder(_settings(tmp_path), model_factory=slow_factory)
    embedder.start_loading()
    while not started.is_set():
        await asyncio.sleep(0.01)

    await embedder.close()
    release.set()
    await asyncio.sleep(0.1)

    assert embedder.ready is False


async def test_event_loop_stays_free_during_inference(tmp_path):
    fake = FakeModel(delay=0.5)
    embedder = await _ready_embedder(tmp_path, fake)

    task = asyncio.create_task(embedder.embed(["ciao"]))
    while not fake.first_call_started.is_set():
        await asyncio.sleep(0.005)

    await asyncio.wait_for(asyncio.sleep(0.01), timeout=0.1)
    assert not task.done()
    await task
    await embedder.close()


async def test_inferences_run_one_at_a_time(tmp_path):
    fake = FakeModel(delay=0.05)
    embedder = await _ready_embedder(tmp_path, fake)

    await asyncio.gather(
        embedder.embed(["a", "b", "c"]),
        embedder.embed(["d", "e", "f"], input_type="query"),
    )

    assert fake.max_active == 1
    await embedder.close()


async def test_query_waits_at_most_one_block_behind_an_ingest(tmp_path):
    fake = FakeModel()
    fake.gate_first_call = True
    embedder = await _ready_embedder(tmp_path, fake)
    ingest_texts = [f"doc{i}" for i in range(MINI_BATCH_SIZE * 3)]

    ingest = asyncio.create_task(embedder.embed(ingest_texts))
    while not fake.first_call_started.is_set():
        await asyncio.sleep(0.005)
    # The first ingest block is running and holds the lock: queue the query.
    query = asyncio.create_task(embedder.embed(["domanda"], input_type="query"))
    await asyncio.sleep(0.05)
    fake.release_first_call.set()
    await asyncio.gather(ingest, query)

    prompted = MINI_QUERY_PROMPT + "domanda"
    order = [call[0] for call in fake.calls]
    assert len(order) == 4
    assert order.index(prompted) < order.index(ingest_texts[MINI_BATCH_SIZE * 2])
    assert order.index(prompted) == 1
    await embedder.close()


async def _wait_first_call(fake: FakeModel) -> None:
    """Wait until the model has started its first (gated) call."""
    while not fake.first_call_started.is_set():
        await asyncio.sleep(0.005)


async def test_query_overtakes_blocks_queued_by_concurrent_ingest_calls(tmp_path):
    # An ingest embeds up to SMART_EMBEDDER_EMBED_CONCURRENCY batches at once,
    # so several of its blocks can already be waiting when a search arrives.
    fake = FakeModel()
    fake.gate_first_call = True
    embedder = await _ready_embedder(tmp_path, fake)

    batches = [[f"doc{i}a", f"doc{i}b"] for i in range(4)]
    ingest = [asyncio.create_task(embedder.embed(batches[0]))]
    await _wait_first_call(fake)
    ingest += [asyncio.create_task(embedder.embed(batch)) for batch in batches[1:]]
    await asyncio.sleep(0.05)
    query = asyncio.create_task(embedder.embed(["domanda"], input_type="query"))
    await asyncio.sleep(0.05)
    fake.release_first_call.set()
    await asyncio.gather(query, *ingest)

    order = [call[0] for call in fake.calls]
    assert order == [
        "doc0a",
        MINI_QUERY_PROMPT + "domanda",
        "doc1a",
        "doc2a",
        "doc3a",
    ]
    assert fake.max_active == 1
    await embedder.close()


async def test_cancelled_caller_holds_the_gate_until_its_worker_ends(tmp_path):
    # A request timeout cancels the caller, but the worker thread keeps
    # running: the next block may start only once that thread has finished.
    fake = FakeModel()
    fake.gate_first_call = True
    embedder = await _ready_embedder(tmp_path, fake)
    first = [f"a{i}" for i in range(MINI_BATCH_SIZE * 2)]
    second = [f"b{i}" for i in range(MINI_BATCH_SIZE * 2)]

    ingest_one = asyncio.create_task(embedder.embed(first))
    await _wait_first_call(fake)
    ingest_two = asyncio.create_task(embedder.embed(second))
    await asyncio.sleep(0.02)
    query = asyncio.create_task(embedder.embed(["domanda"], input_type="query"))
    await asyncio.sleep(0.02)

    ingest_one.cancel()
    with pytest.raises(asyncio.CancelledError):
        await ingest_one
    await asyncio.sleep(0.1)
    assert len(fake.calls) == 1
    assert fake.active == 1

    fake.release_first_call.set()
    await asyncio.gather(ingest_two, query)

    order = [call[0] for call in fake.calls]
    assert order == [
        first[0],
        MINI_QUERY_PROMPT + "domanda",
        second[0],
        second[MINI_BATCH_SIZE],
    ]
    assert fake.max_active == 1
    await embedder.close()


async def test_cancelled_waiter_leaves_the_queue(tmp_path):
    fake = FakeModel()
    fake.gate_first_call = True
    embedder = await _ready_embedder(tmp_path, fake)

    running = asyncio.create_task(embedder.embed(["a"]))
    await _wait_first_call(fake)
    waiting = asyncio.create_task(embedder.embed(["b"]))
    await asyncio.sleep(0.02)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    later = asyncio.create_task(embedder.embed(["c"]))
    await asyncio.sleep(0.02)
    fake.release_first_call.set()
    await asyncio.gather(running, later)

    assert [call[0] for call in fake.calls] == ["a", "c"]
    await embedder.close()


async def test_gate_passes_on_a_grant_whose_waiter_was_cancelled():
    gate = client_module._InferenceGate()
    await gate.acquire(priority=False)
    granted = asyncio.create_task(gate.acquire(priority=False))
    after = asyncio.create_task(gate.acquire(priority=False))
    await asyncio.sleep(0)

    # Grant the gate to ``granted``, then cancel it before it resumes.
    gate.release()
    granted.cancel()
    with pytest.raises(asyncio.CancelledError):
        await granted

    await asyncio.wait_for(after, timeout=1)


async def test_rerank_is_refused_with_rerank_unavailable(tmp_path):
    embedder = InProcessEmbedder(
        _settings(tmp_path), model_factory=lambda p, t: FakeModel()
    )

    with pytest.raises(HTTPException) as info:
        await embedder.rerank("q", ["a", "b"], normalize=True)

    assert info.value.status_code == 422
    assert info.value.detail == {
        "code": "rerank_unavailable",
        "message": "Reranking is not available in the mini profile.",
    }


async def test_contract_info_reports_no_reranker(tmp_path):
    embedder = InProcessEmbedder(
        _settings(tmp_path), model_factory=lambda p, t: FakeModel()
    )

    info = await embedder.get_embedding_contract()

    assert info.contract == build_mini_contract()
    assert info.server_version == f"middleware-inprocess/{__version__}"
    assert info.reranker is None


async def test_wrong_dimension_is_rejected(tmp_path):
    embedder = await _ready_embedder(tmp_path, FakeModel(dim=512))

    with pytest.raises(HTTPException) as info:
        await embedder.embed(["x"])

    assert info.value.status_code == 502
    assert info.value.detail == "dense dimension mismatch"
    await embedder.close()


async def test_empty_input_does_not_touch_the_model(tmp_path):
    fake = FakeModel()
    embedder = await _ready_embedder(tmp_path, fake)

    assert await embedder.embed([]) == []
    assert fake.calls == []
    await embedder.close()


async def test_empty_input_needs_no_loaded_model(tmp_path):
    embedder = InProcessEmbedder(
        _settings(tmp_path), model_factory=lambda p, t: FakeModel()
    )

    assert await embedder.embed([]) == []


def test_numpy_like_vectors_are_converted_to_float_lists():
    class Array:
        def __init__(self, values):
            self._values = values

        def tolist(self):
            return list(self._values)

    assert client_module._as_float_list(Array([1, 2])) == [1.0, 2.0]
    assert client_module._as_float_list((3, 4)) == [3.0, 4.0]


async def test_long_text_is_limited_to_max_tokens(tmp_path, monkeypatch):
    constructed = []
    truncations = []

    class FakeTokenizer:
        truncation = {"direction": "right", "max_length": 512}

        def enable_truncation(self, **kwargs):
            truncations.append(kwargs)

    class FakeTextEmbedding:
        def __init__(self, *args, **kwargs):
            constructed.append((args, kwargs))
            self.model = types.SimpleNamespace(tokenizer=FakeTokenizer())

        def embed(self, texts, batch_size=None):
            return [[0.1] * MINI_DENSE_DIMENSION for _ in texts]

    fake_module = types.ModuleType("fastembed")
    fake_module.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake_module)
    _mark_prepared(tmp_path)

    embedder = InProcessEmbedder(_settings(tmp_path))
    embedder.start_loading()
    await _wait_ready(embedder)

    assert embedder.ready, embedder.load_error
    assert constructed == [
        (
            (MINI_DENSE_MODEL,),
            {
                "specific_model_path": str(model_path(tmp_path)),
                "local_files_only": True,
                "providers": ["CPUExecutionProvider"],
                "threads": 3,
            },
        )
    ]
    assert truncations == [{"max_length": MINI_MAX_TOKENS, "direction": "right"}]
    assert MINI_MAX_TOKENS == 1024
    results = await embedder.embed(["x"])
    assert len(results[0].dense) == MINI_DENSE_DIMENSION
    await embedder.close()


def test_client_module_imports_without_fastembed():
    run_isolated(
        """
import sys
sys.modules["fastembed"] = None
import qdrant_middleware.inprocess.client as client
assert hasattr(client, "InProcessEmbedder")
assert not any(
    name == "huggingface_hub" or name.startswith("huggingface_hub.")
    for name in vars(client)
)
"""
    )


async def test_default_factory_without_fastembed_reports_a_load_error(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    _mark_prepared(tmp_path)
    embedder = InProcessEmbedder(_settings(tmp_path))

    embedder.start_loading()
    await _wait_ready(embedder)

    assert embedder.ready is False
    assert "fastembed" in embedder.load_error
    with pytest.raises(HTTPException) as info:
        await embedder.embed(["x"])
    assert info.value.detail["code"] == "embedder_unavailable"
