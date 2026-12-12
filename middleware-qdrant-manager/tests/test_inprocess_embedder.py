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
from qdrant_middleware.inprocess.client import InProcessEmbedder, _load_reranker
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
    MINI_RERANKER_DIR,
    MINI_RERANKER_MODEL,
    MINI_RERANKER_REVISION,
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
    marker = marker_path(model_dir / MINI_RERANKER_DIR, MINI_RERANKER_REVISION)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(MINI_RERANKER_REVISION, encoding="utf-8")


@pytest.fixture(autouse=True)
def fake_reranker(monkeypatch):
    """Keep these tests independent of ONNX Runtime and model downloads."""

    def load(path, threads):
        assert path.parts[-3:] == (
            MINI_RERANKER_DIR,
            "revisions",
            MINI_RERANKER_REVISION,
        )
        assert threads == 3
        return lambda query, passages: list(map(float, passages))

    monkeypatch.setattr(client_module, "_load_reranker", load)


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
    assert len(results[0].dense) == MINI_DENSE_DIMENSION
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

    assert fake.calls == [[text] for text in texts]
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
    assert order[:5] == [
        "doc0a",
        MINI_QUERY_PROMPT + "domanda",
        "doc1a",
        "doc2a",
        "doc3a",
    ]
    assert sorted(order[5:]) == [batch[1] for batch in batches]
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


def test_onnx_reranker_uses_local_cpu_and_tokenizes_pairs(monkeypatch, tmp_path):
    from unittest.mock import Mock

    ort = Mock()
    tokenizer = Mock()
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(
        sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=tokenizer)
    )
    tok = tokenizer.from_file.return_value
    tok.encode_batch.return_value = [
        types.SimpleNamespace(ids=[1, 2], attention_mask=[1, 1])
    ]
    session = ort.InferenceSession.return_value
    logits = Mock(shape=(1, 1))
    logits.__getitem__ = Mock()
    logits.__getitem__.return_value.tolist.return_value = [2.5]
    session.run.return_value = [logits]

    score = _load_reranker(tmp_path, 3)
    tokenizer.from_file.assert_called_once_with(str(tmp_path / "tokenizer.json"))
    tok.enable_truncation.assert_called_once_with(
        max_length=384, strategy="longest_first"
    )
    options = ort.SessionOptions.return_value
    assert options.intra_op_num_threads == 3
    ort.InferenceSession.assert_called_once_with(
        str(tmp_path / "onnx/model_quantized.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    assert score("question", ["answer"]) == [2.5]
    tok.encode_batch.assert_called_once_with([("question", "answer")])
    session.run.assert_called_once_with(
        ["logits"], {"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}
    )
    logits.shape = (1, 2)
    with pytest.raises(HTTPException) as error:
        score("question", ["answer"])
    assert error.value.status_code == 502


async def test_rerank_sorts_stably_and_normalizes_only_when_requested(tmp_path):
    embedder = await _ready_embedder(tmp_path, FakeModel())
    passages = ["-1000", "0", "1000", "0"]
    raw = await embedder.rerank("q", passages)
    assert [(r.index, r.score) for r in raw] == [(2, 1000), (1, 0), (3, 0), (0, -1000)]
    normalized = await embedder.rerank("q", passages, normalize=True)
    assert [r.score for r in normalized] == [1, 0.5, 0.5, 0]
    for bad in ("nan", "inf", "-inf"):
        with pytest.raises(HTTPException) as error:
            await embedder.rerank("q", [bad], normalize=True)
        assert error.value.status_code == 502
    await embedder.close()


async def test_tuned_factories_and_batches_keep_global_order(tmp_path, monkeypatch):
    from qdrant_middleware.inprocess.autotune import Tuning

    _mark_prepared(tmp_path)
    monkeypatch.setattr(client_module, "resolve_tuning", lambda *_: Tuning(3, 2, 2, 2))
    model = FakeModel()
    pairs = []

    def load_dense(path, threads):
        assert threads == 3
        return model

    def load_reranker(path, threads):
        assert threads == 2

        def score(query, block):
            pairs.append(block)
            return list(map(float, block))

        return score

    embedder = InProcessEmbedder(
        _settings(tmp_path), model_factory=load_dense, reranker_factory=load_reranker
    )
    embedder.start_loading()
    await _wait_ready(embedder)
    texts = ["1", "3", "2"]
    await embedder.embed(texts)
    results = await embedder.rerank("q", texts)
    assert model.calls == pairs == [["1", "3"], ["2"]]
    assert [r.index for r in results] == [1, 2, 0]
    await embedder.close()


async def test_rerank_uses_the_embedding_gate(tmp_path):
    model = FakeModel()
    model.gate_first_call = True
    embedder = await _ready_embedder(tmp_path, model)
    ingest = asyncio.create_task(embedder.embed(["doc"]))
    assert await asyncio.to_thread(model.first_call_started.wait, 2)
    ranking = asyncio.create_task(embedder.rerank("q", ["1"]))
    await asyncio.sleep(0)
    assert len(embedder._gate._queries) == 1
    model.release_first_call.set()
    await asyncio.gather(ingest, ranking)
    await embedder.close()


async def test_missing_reranker_marker_blocks_both_models(tmp_path):
    _mark_prepared(tmp_path)
    marker_path(tmp_path / MINI_RERANKER_DIR, MINI_RERANKER_REVISION).unlink()
    embedder = InProcessEmbedder(
        _settings(tmp_path), model_factory=lambda *_: FakeModel()
    )
    assert await embedder.rerank("q", []) == []
    with pytest.raises(HTTPException) as error:
        await embedder.rerank("q", ["1"])
    assert error.value.detail["code"] == "embedder_loading"
    embedder.start_loading()
    await _wait_ready(embedder)
    assert not embedder.ready and embedder.load_error == NOT_PREPARED
    with pytest.raises(HTTPException) as error:
        await embedder.rerank("q", ["1"])
    assert error.value.detail["code"] == "embedder_unavailable"


async def test_contract_info_reports_reranker(tmp_path):
    embedder = InProcessEmbedder(
        _settings(tmp_path), model_factory=lambda p, t: FakeModel()
    )

    info = await embedder.get_embedding_contract()

    assert info.contract == build_mini_contract()
    assert info.server_version == f"middleware-inprocess/{__version__}"
    assert info.reranker == MINI_RERANKER_MODEL


async def test_wrong_dimension_is_rejected(tmp_path):
    embedder = await _ready_embedder(tmp_path, FakeModel(dim=512))

    with pytest.raises(HTTPException) as info:
        await embedder.embed(["x"])

    assert info.value.status_code == 502
    assert info.value.detail == "dense dimension mismatch"
    await embedder.close()


class _NonFiniteModel:
    """Dense model double whose first component is ``value``."""

    def __init__(self, value: float):
        self.value = value

    def embed(self, texts, batch_size):
        for _ in texts:
            yield [self.value] + [0.0] * (MINI_DENSE_DIMENSION - 1)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
async def test_non_finite_dense_vector_is_rejected(tmp_path, value):
    embedder = await _ready_embedder(tmp_path, _NonFiniteModel(value))

    with pytest.raises(HTTPException) as info:
        await embedder.embed(["x"])

    assert info.value.status_code == 502
    assert info.value.detail == "invalid dense vector"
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


class _FakeTokenizer:
    """Records how the factory configures the ``tokenizers`` tokenizer."""

    loaded_from: list[str] = []

    def __init__(self):
        self.truncation = None
        self.padding = None

    @classmethod
    def from_file(cls, path):
        cls.loaded_from.append(path)
        return cls()

    def token_to_id(self, token):
        return {"<pad>": 0}.get(token)

    def enable_truncation(self, **kwargs):
        self.truncation = kwargs

    def enable_padding(self, **kwargs):
        self.padding = kwargs


def _install_fake_fastembed(monkeypatch) -> list:
    """Replace ``fastembed`` and ``tokenizers`` with recording doubles.

    Returns:
        The list each constructed model is appended to.
    """
    constructed = []

    class CustomTextEmbedding:
        """Mimics the base: it loads the tokenizer from the model directory."""

        def __init__(self, model_name, **kwargs):
            constructed.append(self)
            self.model_name = model_name
            self.kwargs = kwargs
            self._load_tokenizer(Path(kwargs["specific_model_path"]))

        def embed(self, texts, batch_size):
            return [[0.1] * MINI_DENSE_DIMENSION for _ in texts]

    modules = {
        "fastembed": types.ModuleType("fastembed"),
        "fastembed.common": types.ModuleType("fastembed.common"),
        "fastembed.common.model_description": types.ModuleType(
            "fastembed.common.model_description"
        ),
        "fastembed.text": types.ModuleType("fastembed.text"),
        "fastembed.text.custom_text_embedding": types.ModuleType(
            "fastembed.text.custom_text_embedding"
        ),
        "tokenizers": types.ModuleType("tokenizers"),
    }
    description = modules["fastembed.common.model_description"]
    description.DenseModelDescription = types.SimpleNamespace
    description.ModelSource = types.SimpleNamespace
    description.PoolingType = types.SimpleNamespace(DISABLED="DISABLED")
    custom = modules["fastembed.text.custom_text_embedding"]
    custom.CustomTextEmbedding = CustomTextEmbedding
    custom.PostprocessingConfig = types.SimpleNamespace
    modules["tokenizers"].Tokenizer = _FakeTokenizer
    _FakeTokenizer.loaded_from = []
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return constructed


async def test_default_factory_runs_the_pooled_onnx_output_on_cpu(
    tmp_path, monkeypatch
):
    constructed = _install_fake_fastembed(monkeypatch)
    _mark_prepared(tmp_path)

    embedder = InProcessEmbedder(_settings(tmp_path))
    embedder.start_loading()
    await _wait_ready(embedder)

    assert embedder.ready, embedder.load_error
    [model] = constructed
    assert model.model_name == MINI_DENSE_MODEL
    assert model.kwargs == {
        "specific_model_path": str(model_path(tmp_path)),
        "local_files_only": True,
        "providers": ["CPUExecutionProvider"],
        "threads": 3,
    }
    [registered] = type(model).SUPPORTED_MODELS
    assert registered.model == MINI_DENSE_MODEL
    assert registered.sources.hf == "onnx-community/harrier-oss-v1-270m-ONNX"
    assert registered.model_file == "onnx/model.onnx"
    assert registered.additional_files == ["onnx/model.onnx_data"]
    assert registered.dim == MINI_DENSE_DIMENSION == 640
    postprocessing = type(model).POSTPROCESSING_MAPPING[MINI_DENSE_MODEL]
    assert postprocessing.pooling == "DISABLED"
    assert postprocessing.output_name == "sentence_embedding"
    assert postprocessing.normalization is True
    results = await embedder.embed(["x"])
    assert len(results[0].dense) == MINI_DENSE_DIMENSION
    await embedder.close()


async def test_long_text_is_limited_to_max_tokens(tmp_path, monkeypatch):
    constructed = _install_fake_fastembed(monkeypatch)
    _mark_prepared(tmp_path)

    embedder = InProcessEmbedder(_settings(tmp_path))
    embedder.start_loading()
    await _wait_ready(embedder)

    assert embedder.ready, embedder.load_error
    tokenizer = constructed[0].tokenizer
    assert _FakeTokenizer.loaded_from == [str(model_path(tmp_path) / "tokenizer.json")]
    assert tokenizer.truncation == {"max_length": MINI_MAX_TOKENS, "direction": "right"}
    assert MINI_MAX_TOKENS == 1024
    assert tokenizer.padding == {
        "direction": "right",
        "pad_id": 0,
        "pad_token": "<pad>",
    }
    assert constructed[0].special_token_to_id == {}
    await embedder.close()


def test_client_module_imports_without_fastembed():
    run_isolated(
        """
import sys
sys.modules["fastembed"] = None
sys.modules["tokenizers"] = None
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
