"""API rules of the mini profile, and proof that BM25 documents flow unchanged.

Mini requires sparse IDF and uses the shared search and reranking pipeline.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from qdrant_client import models

import qdrant_middleware.api.routers.collections as collections_router
import qdrant_middleware.api.routers.query as query_router
from qdrant_middleware.api.dependencies import get_embedder_client, get_qdrant_client
from qdrant_middleware.clients.embedder import EmbeddingResult
from qdrant_middleware.core.config import Settings
from qdrant_middleware.inprocess.client import InProcessEmbedder
from qdrant_middleware.inprocess.contract import (
    build_mini_contract,
    canonical_fingerprint,
)
from qdrant_middleware.inprocess.profile import (
    BM25_MODEL,
    BM25_OPTIONS,
    MINI_DENSE_DIMENSION,
    MINI_QUERY_PROMPT,
)
from qdrant_middleware.main import create_app
from test_inprocess_embedder import _mark_prepared
from qdrant_middleware.schemas.collections import CollectionReport
from qdrant_middleware.schemas.embedding_contract import (
    EmbedderContractInfo,
    EmbeddingCompatibility,
    EmbeddingContract,
)
from qdrant_middleware.services.vector_reindex import VectorReindexManager
from test_vector_reindex import _contract, _Qdrant as _ReindexQdrant
from test_vector_reindex import _wait_for_worker

IDF_DETAIL = {
    "code": "sparse_idf_required",
    "message": (
        "The mini profile computes BM25 in Qdrant, which needs the IDF modifier. "
        "Set sparse_idf to true."
    ),
}
CREATE_BODY = {
    "collection_name": "docs",
    "dense_on_disk": True,
    "quantization": False,
    "sparse_idf": False,
    "sparse_on_disk": True,
}


class FakeModel:
    """Dense model double returning constant vectors of the mini dimension."""

    def embed(self, texts, batch_size):
        return [[0.5] * MINI_DENSE_DIMENSION for _ in texts]


class FakeQdrant:
    """Qdrant double holding one collection and recording writes and queries."""

    def __init__(self, contract: EmbeddingContract | None = None):
        contract = contract or build_mini_contract()
        self.config = SimpleNamespace(
            metadata={
                "hybrid_manager": {
                    "metadata_schema": 2,
                    "embedding_contract": contract.model_dump(mode="json"),
                    "active_vectors": {"dense": "dense", "sparse": "sparse"},
                }
            }
        )
        self.upserted = []
        self.queries = []
        self.points = []

    async def get_collection(self, collection_name):
        return SimpleNamespace(payload_schema={}, config=self.config)

    async def upsert(self, **kwargs):
        self.upserted.extend(kwargs["points"])

    async def query_points(self, **kwargs):
        self.queries.append(kwargs)
        return SimpleNamespace(points=self.points)


class StandardEmbedder:
    """Standard-profile embedder double: a contract and fixed vectors."""

    async def get_embedding_contract(self):
        return EmbedderContractInfo(contract=_contract("b"), server_version="test")

    async def embed(self, texts, **kwargs):
        return [
            EmbeddingResult(
                dense=[0.1], sparse=models.SparseVector(indices=[0], values=[1.0])
            )
            for _ in texts
        ]


def _settings(backend: str, model_dir: Path | None = None) -> Settings:
    """Return isolated unauthenticated loopback settings for ``backend``."""
    kwargs = {
        "QDRANT_API_HOST": "127.0.0.1",
        "QDRANT_COLLECTION": "docs",
        "MIDDLEWARE_API_TOKENS": "",
        "MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL": True,
        "RETRY_MAX_ATTEMPTS": 1,
        "RETRY_BASE_DELAY": 0,
        "EMBEDDING_BACKEND": backend,
    }
    if model_dir is not None:
        kwargs["INPROCESS_MODEL_DIR"] = str(model_dir)
    return Settings(**kwargs)


async def _mini_embedder(model_dir: Path) -> tuple[Settings, InProcessEmbedder]:
    """Return mini settings and a loaded embedder over a fake dense model."""
    _mark_prepared(model_dir)
    settings = _settings("inprocess", model_dir)

    def score(query, passage):
        assert query == "scadenza"
        return {"yesterday": -2.0, "tomorrow": 2.0}[passage]

    embedder = InProcessEmbedder(
        settings,
        model_factory=lambda *_: FakeModel(),
        reranker_factory=lambda *_: (
            lambda query, block: [score(query, p) for p in block]
        ),
    )
    embedder.start_loading()
    for _attempt in range(500):
        if embedder.ready:
            return settings, embedder
        await asyncio.sleep(0.01)
    pytest.fail("the fake model did not load")


def _client(settings: Settings, qdrant, embedder) -> httpx.AsyncClient:
    """Return an ASGI client over an app wired to the given doubles."""
    app = create_app(settings)
    app.dependency_overrides[get_qdrant_client] = lambda: qdrant
    app.dependency_overrides[get_embedder_client] = lambda: embedder
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


@pytest.fixture
def recorded_searches(monkeypatch):
    """Replace the hybrid query by a recorder returning no hits."""
    requests = []

    async def no_hits(request, *args, **kwargs):
        requests.append(request)
        return []

    monkeypatch.setattr(query_router, "run_hybrid_query", no_hits)
    return requests


# --- search: reranking ----------------------------------------------------


@pytest.mark.parametrize("normalize", [True, False])
async def test_mini_search_reranks_text_and_keeps_fusion_scores(tmp_path, normalize):
    settings, embedder = await _mini_embedder(tmp_path)
    qdrant = FakeQdrant()
    qdrant.points = [
        SimpleNamespace(id="a", score=0.9, payload={"text": "yesterday"}),
        SimpleNamespace(id="b", score=0.8, payload={"text": "tomorrow"}),
        SimpleNamespace(id="c", score=0.7, payload={"text": "outside window"}),
    ]
    async with _client(settings, qdrant, embedder) as client:
        response = await client.post(
            "/query/search",
            json={
                "query": "scadenza",
                "rerank": True,
                "rerank_top_k": 2,
                "rerank_normalize": normalize,
                "with_payload": ["title"],
            },
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["reranked"] is True
    rows = data["results"]
    assert [(r["id"], r["score"]) for r in rows] == [("b", 0.8), ("a", 0.9), ("c", 0.7)]
    assert rows[0]["rerank_score"] == pytest.approx(0.880797 if normalize else 2)
    assert rows[2]["rerank_score"] is None
    assert all("text" not in row["payload"] for row in rows)
    await embedder.close()


async def test_mini_search_respects_default_and_explicit_opt_out(
    tmp_path, recorded_searches
):
    settings, embedder = await _mini_embedder(tmp_path)
    async with _client(settings, FakeQdrant(), embedder) as client:
        omitted = await client.post("/query/search", json={"query": "scadenza"})
        explicit = await client.post(
            "/query/search", json={"query": "scadenza", "rerank": False}
        )

    for response in (omitted, explicit):
        assert response.status_code == 200, response.text
        assert response.json()["reranked"] is False
    assert [request.rerank for request in recorded_searches] == [True, False]
    await embedder.close()


async def test_standard_search_accepts_rerank_true(recorded_searches):
    # Characterization: written before the mini rule, passing unchanged.
    async with _client(
        _settings("smart-embedder"), FakeQdrant(_contract("b")), StandardEmbedder()
    ) as client:
        response = await client.post(
            "/query/search", json={"query": "scadenza", "rerank": True}
        )

    assert response.status_code == 200, response.text
    assert [request.rerank for request in recorded_searches] == [True]


# --- collections: IDF -----------------------------------------------------


async def test_create_collection_with_sparse_idf_false_is_422_in_mini(tmp_path):
    settings, embedder = await _mini_embedder(tmp_path)
    async with _client(settings, object(), embedder) as client:
        response = await client.post("/collections", json=CREATE_BODY)

    assert response.status_code == 422
    assert response.json()["detail"] == IDF_DETAIL
    await embedder.close()


@pytest.mark.parametrize("method", ["put", "patch"])
async def test_schema_toggle_sparse_idf_false_is_422_in_mini(tmp_path, method):
    settings, embedder = await _mini_embedder(tmp_path)
    async with _client(settings, object(), embedder) as client:
        response = await client.request(
            method.upper(),
            "/collections/docs/schema-toggles",
            json={"sparse_idf": False},
        )

    assert response.status_code == 422
    assert response.json()["detail"] == IDF_DETAIL
    await embedder.close()


async def test_create_collection_keeps_sparse_idf_required_in_mini(tmp_path):
    settings, embedder = await _mini_embedder(tmp_path)
    body = {key: value for key, value in CREATE_BODY.items() if key != "sparse_idf"}
    async with _client(settings, object(), embedder) as client:
        response = await client.post("/collections", json=body)

    assert response.status_code == 400
    assert any(
        error["loc"][-1] == "sparse_idf" and error["type"] == "missing"
        for error in response.json()["detail"]
    )
    await embedder.close()


async def test_schema_toggle_without_sparse_idf_is_not_refused_in_mini(
    tmp_path, monkeypatch
):
    updates = []

    async def record_update(client, collection_name, schema, settings):
        updates.append(schema)

    async def stub_report(*args, **kwargs):
        return CollectionReport(
            collection_name="docs", exists=True, schema_ok=True, quantization="none"
        )

    monkeypatch.setattr(
        collections_router, "update_collection_schema_toggles", record_update
    )
    monkeypatch.setattr(collections_router, "collection_report", stub_report)
    settings, embedder = await _mini_embedder(tmp_path)
    async with _client(settings, FakeQdrant(), embedder) as client:
        response = await client.patch(
            "/collections/docs/schema-toggles", json={"sparse_on_disk": False}
        )

    assert response.status_code == 200, response.text
    assert [schema.sparse_idf for schema in updates] == [None]
    await embedder.close()


async def test_standard_create_collection_accepts_sparse_idf_false(monkeypatch):
    # Characterization: written before the mini rule, passing unchanged.
    created = []

    async def record_create(client, collection_name, recreate, schema, **kwargs):
        created.append(schema)
        return True

    async def stub_report(*args, **kwargs):
        return CollectionReport(
            collection_name="docs",
            exists=True,
            schema_ok=True,
            quantization="none",
            embedding_compatibility=EmbeddingCompatibility(
                status="compatible", message="ok"
            ),
        )

    class MissingCollection:
        """Qdrant double whose collection does not exist yet."""

        async def get_collection(self, collection_name):
            raise ValueError("Collection `docs` not found")

    monkeypatch.setattr(collections_router, "create_collection", record_create)
    monkeypatch.setattr(collections_router, "collection_report", stub_report)
    async with _client(
        _settings("smart-embedder"), MissingCollection(), StandardEmbedder()
    ) as client:
        response = await client.post("/collections", json=CREATE_BODY)

    assert response.status_code == 200, response.text
    assert [schema.sparse_idf for schema in created] == [False]


# --- contract compatibility ----------------------------------------------


async def test_basic_collection_is_incompatible_in_mini(tmp_path):
    settings, embedder = await _mini_embedder(tmp_path)
    qdrant = FakeQdrant(_contract("a"))
    async with _client(settings, qdrant, embedder) as client:
        ingest = await client.post(
            "/points/ingest-chunks",
            json={
                "chunks": [{"id": 1, "text": "alpha"}],
                "source_id": "doc_a",
                "collection_name": "docs",
            },
        )
        search = await client.post("/query/search", json={"query": "alpha"})

    for response in (ingest, search):
        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert detail["code"] == "embedding_contract_mismatch"
        assert detail["status"] == "incompatible"
    assert qdrant.upserted == []
    assert qdrant.queries == []
    await embedder.close()


def _earlier_mini_contract() -> EmbeddingContract:
    """Contract stamped by the earlier mini model (Qwen3-Embedding-0.6B, 1024)."""
    compatibility = build_mini_contract().model_dump(
        mode="json", exclude={"fingerprint"}
    )
    compatibility["dense"] = {
        "model": "Qdrant/Qwen3-Embedding-0.6B-onnx",
        "revision": "af95f2c416ffe9379369ad64f9113e865db6112c",
        "dimension": 1024,
        "normalization": "qdrant_cosine",
    }
    return EmbeddingContract.model_validate(
        {**compatibility, "fingerprint": canonical_fingerprint(compatibility)}
    )


async def test_earlier_mini_model_collection_is_incompatible(tmp_path):
    settings, embedder = await _mini_embedder(tmp_path)
    qdrant = FakeQdrant(_earlier_mini_contract())
    async with _client(settings, qdrant, embedder) as client:
        ingest = await client.post(
            "/points/ingest-chunks",
            json={
                "chunks": [{"id": 1, "text": "alpha"}],
                "source_id": "doc_a",
                "collection_name": "docs",
            },
        )
        search = await client.post("/query/search", json={"query": "alpha"})

    for response in (ingest, search):
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["code"] == "embedding_contract_mismatch"
    assert qdrant.upserted == []
    assert qdrant.queries == []
    await embedder.close()


# --- BM25 documents reach Qdrant unchanged --------------------------------


async def test_ingest_sends_a_bm25_document_to_qdrant(tmp_path):
    settings, embedder = await _mini_embedder(tmp_path)
    qdrant = FakeQdrant()
    async with _client(settings, qdrant, embedder) as client:
        response = await client.post(
            "/points/ingest-chunks",
            json={
                "chunks": [{"id": 1, "text": "alpha beta"}],
                "source_id": "doc_a",
                "collection_name": "docs",
            },
        )

    assert response.status_code == 200, response.text
    (point,) = qdrant.upserted
    assert point.vector["sparse"] == models.Document(
        text="alpha beta", model=BM25_MODEL, options=dict(BM25_OPTIONS)
    )
    assert len(point.vector["dense"]) == MINI_DENSE_DIMENSION
    await embedder.close()


async def test_search_prefetch_uses_a_bm25_document_without_the_prompt(tmp_path):
    settings, embedder = await _mini_embedder(tmp_path)
    qdrant = FakeQdrant()
    async with _client(settings, qdrant, embedder) as client:
        response = await client.post("/query/search", json={"query": "scadenza"})

    assert response.status_code == 200, response.text
    (query,) = qdrant.queries
    dense, sparse = query["prefetch"]
    assert dense.using == "dense"
    assert len(dense.query) == MINI_DENSE_DIMENSION
    assert sparse.using == "sparse"
    assert sparse.query == models.Document(
        text="scadenza", model=BM25_MODEL, options=dict(BM25_OPTIONS)
    )
    assert MINI_QUERY_PROMPT not in sparse.query.text
    await embedder.close()


async def test_reindex_to_mini_writes_bm25_documents_into_an_idf_target(tmp_path):
    settings, embedder = await _mini_embedder(tmp_path)
    # A basic-profile collection built without the IDF modifier.
    qdrant = _ReindexQdrant([{"text": "one"}, {"text": "two"}], source_sparse_idf=False)
    manager = VectorReindexManager()

    started = await manager.start(qdrant, embedder, "docs", settings)
    await _wait_for_worker(manager)

    target = qdrant.last_sparse_vectors_config[started.target_vectors.sparse]
    assert target.modifier == models.Modifier.IDF
    for point, text in zip(qdrant.points, ["one", "two"]):
        vectors = point["vectors"]
        assert vectors[started.target_vectors.sparse] == models.Document(
            text=text, model=BM25_MODEL, options=dict(BM25_OPTIONS)
        )
        assert len(vectors[started.target_vectors.dense]) == MINI_DENSE_DIMENSION
    await embedder.close()
