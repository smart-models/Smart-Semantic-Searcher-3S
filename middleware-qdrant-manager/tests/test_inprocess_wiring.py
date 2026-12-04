"""Tests that wire the in-process embedder into startup and readiness."""

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException

from isolated_python import run_isolated
from qdrant_middleware.api.dependencies import (
    get_embedder_client,
    require_operational_readiness,
)
from qdrant_middleware.clients.embedder import EmbedderClient
from qdrant_middleware.clients.embedder_factory import create_embedder
from qdrant_middleware.core import lifespan as lifecycle
from qdrant_middleware.core.config import Settings
from qdrant_middleware.inprocess.bootstrap import marker_path
from qdrant_middleware.inprocess.client import InProcessEmbedder
from qdrant_middleware.inprocess.profile import (
    BM25_MODEL,
    MINI_DENSE_DIMENSION,
    MINI_DENSE_MODEL,
    MINI_DENSE_REVISION,
)
from qdrant_middleware.main import create_app

SETTINGS_KWARGS = {
    "QDRANT_API_HOST": "127.0.0.1",
    "MIDDLEWARE_API_TOKENS": "",
    "MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL": True,
    "HEALTH_PROBE_INTERVAL": 3600,
}


def _settings(backend: str, model_dir: Path | None = None) -> Settings:
    """Return isolated unauthenticated loopback settings for ``backend``."""
    kwargs = dict(SETTINGS_KWARGS, EMBEDDING_BACKEND=backend)
    if model_dir is not None:
        kwargs["INPROCESS_MODEL_DIR"] = str(model_dir)
    return Settings(**kwargs)


class FakeModel:
    """Dense model double returning constant vectors."""

    def embed(self, texts, batch_size):
        return [[0.5] * MINI_DENSE_DIMENSION for _ in texts]


class FakeQdrant:
    """Qdrant double answering the calls the probe makes."""

    def __init__(self, version="1.20.0", info_error=None):
        self.version = version
        self.info_error = info_error

    async def get_collections(self):
        return SimpleNamespace(collections=[])

    async def info(self):
        if self.info_error is not None:
            raise self.info_error
        return SimpleNamespace(title="qdrant", version=self.version, commit=None)

    async def close(self):
        return None


def _prepared_dir(tmp_path: Path) -> Path:
    """Return a model directory carrying the pinned completion marker."""
    marker = marker_path(tmp_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(MINI_DENSE_REVISION, encoding="utf-8")
    return tmp_path


def _embedder(settings: Settings, factory=None) -> InProcessEmbedder:
    """Return an embedder whose model loads through ``factory``."""
    return InProcessEmbedder(
        settings, model_factory=factory or (lambda *_: FakeModel())
    )


def _blocked_factory(release: threading.Event):
    """Return a model factory that waits for ``release`` before loading."""

    def factory(path, threads):
        release.wait(timeout=10)
        return FakeModel()

    return factory


@asynccontextmanager
async def _running(monkeypatch, settings, qdrant, embedder):
    """Run the real lifespan of an app and yield it with an ASGI client."""
    monkeypatch.setattr(lifecycle, "create_qdrant_client", lambda _: qdrant)
    monkeypatch.setattr(lifecycle, "_align_existing_strict_mode", AsyncMock())
    app = create_app(settings)
    app.state.embedder = embedder
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            yield app, client


async def _ready_response(monkeypatch, tmp_path, qdrant, path="/readyz"):
    """Start the app, wait for the model, re-probe and GET ``path``."""
    settings = _settings("inprocess", _prepared_dir(tmp_path))
    embedder = _embedder(settings)
    async with _running(monkeypatch, settings, qdrant, embedder) as (app, client):
        deadline = time.monotonic() + 5
        while not embedder.ready:
            assert time.monotonic() < deadline, "model did not load"
            await asyncio.sleep(0.01)
        await app.state.health_probe.probe_once()
        return await client.get(path)


def test_factory_returns_the_http_client_by_default():
    embedder = create_embedder(_settings("smart-embedder"))

    assert isinstance(embedder, EmbedderClient)


def test_factory_returns_the_inprocess_embedder_for_the_inprocess_backend(tmp_path):
    embedder = create_embedder(_settings("inprocess", tmp_path))

    assert isinstance(embedder, InProcessEmbedder)
    assert embedder.ready is False


async def test_readyz_is_503_while_the_model_loads(monkeypatch, tmp_path):
    release = threading.Event()
    settings = _settings("inprocess", _prepared_dir(tmp_path))
    embedder = _embedder(settings, _blocked_factory(release))
    try:
        async with _running(monkeypatch, settings, FakeQdrant(), embedder) as (
            _,
            client,
        ):
            response = await client.get("/readyz")
    finally:
        release.set()

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["embedder"] == "unreachable"
    assert body["embedder_detail"] == "loading"
    assert body["rerank_available"] is False


async def test_readyz_is_200_when_the_model_is_ready_and_qdrant_supports_bm25(
    monkeypatch, tmp_path
):
    response = await _ready_response(monkeypatch, tmp_path, FakeQdrant("1.20.0"))

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["embedder"] == "reachable"
    assert body["embedder_profile"] == "mini"
    assert body["embedder_detail"] is None
    assert body["rerank_available"] is False
    assert body["embedder_models"] == {
        "dense": MINI_DENSE_MODEL,
        "sparse": BM25_MODEL,
        "colbert": None,
        "reranker": None,
    }


async def test_readyz_is_503_on_qdrant_older_than_1_19_0(monkeypatch, tmp_path):
    response = await _ready_response(monkeypatch, tmp_path, FakeQdrant("1.18.2"))

    assert response.status_code == 503
    assert response.json()["embedder_detail"] == (
        "Qdrant 1.18.2 is older than 1.19.0: server-side BM25 is unavailable"
    )


async def test_readyz_is_503_when_the_qdrant_version_is_unreadable(
    monkeypatch, tmp_path
):
    response = await _ready_response(monkeypatch, tmp_path, FakeQdrant("latest"))

    assert response.status_code == 503
    assert "could not be read" in response.json()["embedder_detail"]


async def test_readyz_is_503_when_qdrant_info_raises(monkeypatch, tmp_path):
    qdrant = FakeQdrant(info_error=RuntimeError("boom"))

    response = await _ready_response(monkeypatch, tmp_path, qdrant)

    assert response.status_code == 503
    assert "could not be read" in response.json()["embedder_detail"]


async def test_readyz_body_is_unchanged_for_the_standard_backend(monkeypatch):
    settings = _settings("smart-embedder")
    embedder = SimpleNamespace(close=AsyncMock())
    async with _running(monkeypatch, settings, FakeQdrant(), embedder) as (
        app,
        client,
    ):
        app.state.health_probe.embedder_reachable = True
        ready = await client.get("/readyz")
        app.state.health_probe.embedder_reachable = False
        not_ready = await client.get("/readyz")

    assert ready.status_code == 200
    assert not_ready.status_code == 503
    for body in (ready.json(), not_ready.json()):
        assert "embedder_detail" not in body
        assert "rerank_available" not in body


async def test_search_before_model_ready_is_refused_by_readiness(monkeypatch, tmp_path):
    release = threading.Event()
    settings = _settings("inprocess", _prepared_dir(tmp_path))
    embedder = _embedder(settings, _blocked_factory(release))
    try:
        async with _running(monkeypatch, settings, FakeQdrant(), embedder) as (
            _,
            client,
        ):
            response = await client.post("/query/search", json={"query": "hello"})
    finally:
        release.set()

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "dependencies_unavailable"
    assert detail["unavailable"] == ["in-process embedder"]


async def test_lifespan_creates_and_starts_the_inprocess_embedder(
    monkeypatch, tmp_path
):
    settings = _settings("inprocess", _prepared_dir(tmp_path))
    monkeypatch.setattr(lifecycle, "create_qdrant_client", lambda _: FakeQdrant())
    monkeypatch.setattr(lifecycle, "_align_existing_strict_mode", AsyncMock())
    created = []

    def factory(settings_):
        created.append(_embedder(settings_))
        return created[0]

    monkeypatch.setattr(lifecycle, "create_embedder", factory)
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        assert app.state.embedder is created[0]
        deadline = time.monotonic() + 5
        while not created[0].ready:
            assert time.monotonic() < deadline, "model did not load"
            await asyncio.sleep(0.01)
        probe = app.state.health_probe
        assert probe.embedder_url is None
        await probe.probe_once()
        assert probe.embedder_reachable is True


def test_get_embedder_client_with_inprocess_never_creates_an_instance(tmp_path):
    app = create_app(_settings("inprocess", tmp_path))

    with pytest.raises(HTTPException) as exc:
        get_embedder_client(SimpleNamespace(app=app))

    assert exc.value.status_code == 503
    assert exc.value.detail["code"] == "embedder_unavailable"
    assert app.state.embedder is None


def test_get_embedder_client_with_inprocess_returns_the_lifespan_instance(tmp_path):
    app = create_app(_settings("inprocess", tmp_path))
    app.state.embedder = object()

    assert get_embedder_client(SimpleNamespace(app=app)) is app.state.embedder


def _readiness_request(settings: Settings) -> SimpleNamespace:
    """Return a request whose app reports Qdrant up and the embedder down."""
    state = SimpleNamespace(
        settings=settings,
        health_probe=SimpleNamespace(reachable=True, embedder_reachable=False),
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


def test_readiness_names_the_in_process_embedder_for_the_inprocess_backend(tmp_path):
    request = _readiness_request(_settings("inprocess", tmp_path))

    with pytest.raises(HTTPException) as exc:
        require_operational_readiness(request)

    assert exc.value.detail["unavailable"] == ["in-process embedder"]
    assert "in-process embedder" in exc.value.detail["message"]


def test_readiness_message_carries_the_embedder_detail_for_the_inprocess_backend(
    tmp_path,
):
    request = _readiness_request(_settings("inprocess", tmp_path))
    request.app.state.health_probe.embedder_detail = (
        "Qdrant 1.18.2 is older than 1.19.0: server-side BM25 is unavailable"
    )

    with pytest.raises(HTTPException) as exc:
        require_operational_readiness(request)

    assert exc.value.detail["message"] == (
        "Operations are disabled until Qdrant and in-process embedder are both "
        "reachable. Embedder detail: Qdrant 1.18.2 is older than 1.19.0: "
        "server-side BM25 is unavailable"
    )


def test_readiness_message_ignores_the_embedder_detail_for_the_standard_backend():
    request = _readiness_request(_settings("smart-embedder"))
    request.app.state.health_probe.embedder_detail = "loading"

    with pytest.raises(HTTPException) as exc:
        require_operational_readiness(request)

    assert exc.value.detail["message"] == (
        "Operations are disabled until Qdrant and Smart Embedder are both reachable."
    )


def test_readiness_message_is_unchanged_for_the_standard_backend():
    request = _readiness_request(_settings("smart-embedder"))

    with pytest.raises(HTTPException) as exc:
        require_operational_readiness(request)

    assert exc.value.detail == {
        "code": "dependencies_unavailable",
        "message": (
            "Operations are disabled until Qdrant and Smart Embedder "
            "are both reachable."
        ),
        "unavailable": ["Smart Embedder"],
    }


def test_standard_app_starts_without_fastembed_or_huggingface_hub():
    run_isolated(
        """
import sys
sys.modules["fastembed"] = None
sys.modules["huggingface_hub"] = None
from fastapi.testclient import TestClient
from qdrant_middleware.clients.embedder import EmbedderClient
from qdrant_middleware.clients.embedder_factory import create_embedder
from qdrant_middleware.core.config import Settings
from qdrant_middleware.main import create_app

settings = Settings(
    _env_file=None,
    EMBEDDING_BACKEND="smart-embedder",
    QDRANT_API_HOST="127.0.0.1",
    MIDDLEWARE_API_TOKENS="",
    MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
)
assert isinstance(create_embedder(settings), EmbedderClient)
response = TestClient(create_app(settings)).get("/livez")
assert response.status_code == 200, response.text
"""
    )
