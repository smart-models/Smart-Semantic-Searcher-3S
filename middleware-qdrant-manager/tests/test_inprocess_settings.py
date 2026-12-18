"""Tests for the embedding backend setting and its derived effective values."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from qdrant_client.models import Modifier

from qdrant_middleware.core.config import Settings
from qdrant_middleware.inprocess.profile import MINI_DENSE_DIMENSION, MINI_MAX_THREADS
from qdrant_middleware.main import create_app
from qdrant_middleware.repositories import qdrant_collections
from qdrant_middleware.schemas.collections import CollectionSchema
from qdrant_middleware.services.collection_schema import (
    _sparse_vector_params,
    _validate_schema,
)
from qdrant_middleware.services.query_executor import QueryRequest
from qdrant_middleware.services.vector_reindex import VectorReindexManager
from test_collections_runtime_behaviour import RecordingCreateClient
from test_schema_structural_validation import _collection_info
from test_vector_reindex import _Embedder, _Qdrant, _wait_for_worker


def make_settings(**overrides) -> Settings:
    """Build isolated, unauthenticated loopback settings with ``overrides``."""
    return Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
        RETRY_MAX_ATTEMPTS=1,
        RETRY_BASE_DELAY=0,
        **overrides,
    )


def _frontend_config(settings: Settings) -> tuple[str, dict]:
    """Return the raw ``config.js`` body and its decoded JSON object."""
    body = TestClient(create_app(settings)).get("/assets/config.js").text
    payload = json.loads(body.removeprefix("window.QHM_CONFIG=").removesuffix(";"))
    return body, payload


STANDARD_EXEMPT_PATHS = frozenset(
    {
        "/health",
        "/stats",
        "/metrics",
        "/points/ingest",
        "/points/ingest-chunks",
        "/points/export",
    }
)


def test_backend_defaults_to_smart_embedder():
    settings = make_settings()

    assert settings.embedding_backend == "smart-embedder"
    assert settings.rerank_available is True
    assert settings.inprocess_embed_threads == 4
    assert settings.inprocess_model_dir == Path("/app/mini_model")


def test_inprocess_supports_rerank():
    settings = make_settings(EMBEDDING_BACKEND="inprocess", QUERY_DEFAULT_RERANK="true")

    assert settings.rerank_available is True
    assert settings.effective_default_rerank is True


def test_standard_effective_default_rerank_follows_the_setting():
    assert make_settings(QUERY_DEFAULT_RERANK="true").effective_default_rerank is True
    assert make_settings(QUERY_DEFAULT_RERANK="false").effective_default_rerank is False


def test_inprocess_forces_sparse_idf():
    settings = make_settings(EMBEDDING_BACKEND="inprocess", SPARSE_IDF="false")

    assert settings.effective_sparse_idf is True


def test_standard_effective_sparse_idf_follows_the_setting():
    assert make_settings(SPARSE_IDF="true").effective_sparse_idf is True
    assert make_settings(SPARSE_IDF="false").effective_sparse_idf is False


def test_inprocess_dense_dim_is_the_model_output_whatever_dense_dim_says():
    settings = make_settings(EMBEDDING_BACKEND="inprocess", DENSE_DIM="1024")

    assert MINI_DENSE_DIMENSION == 640
    assert settings.effective_dense_dim == MINI_DENSE_DIMENSION


def test_standard_effective_dense_dim_follows_the_setting():
    assert make_settings().effective_dense_dim == 1024
    assert make_settings(DENSE_DIM="768").effective_dense_dim == 768


async def test_inprocess_collection_is_created_at_the_model_dimension():
    settings = make_settings(EMBEDDING_BACKEND="inprocess", DENSE_DIM="1024")
    client = RecordingCreateClient()

    await qdrant_collections.create_collection(
        client, "demo", recreate=False, schema=CollectionSchema(), settings=settings
    )

    dense = client.create_kwargs["vectors_config"][settings.dense_vector_name]
    assert dense.size == MINI_DENSE_DIMENSION


async def test_standard_collection_is_created_at_dense_dim():
    settings = make_settings(DENSE_DIM="768")
    client = RecordingCreateClient()

    await qdrant_collections.create_collection(
        client, "demo", recreate=False, schema=CollectionSchema(), settings=settings
    )

    assert client.create_kwargs["vectors_config"]["dense"].size == 768


def _dense_size_findings(settings: Settings, size: int, dimension=None) -> list:
    info = _collection_info(settings=settings)
    info.config.params.vectors[settings.dense_vector_name].size = size
    return [
        finding.message
        for finding in _validate_schema(
            info, CollectionSchema(), settings, dense_dimension=dimension
        )
        if finding.category == "dense" and finding.field == "size"
    ]


def test_inprocess_schema_expects_the_model_dimension_without_a_contract():
    settings = make_settings(EMBEDDING_BACKEND="inprocess", DENSE_DIM="1024")

    assert _dense_size_findings(settings, MINI_DENSE_DIMENSION) == []
    assert _dense_size_findings(settings, 1024) == [
        f"dense size mismatch: expected {MINI_DENSE_DIMENSION}, got 1024"
    ]


def test_inprocess_schema_follows_a_stored_contract_dimension():
    settings = make_settings(EMBEDDING_BACKEND="inprocess")

    assert _dense_size_findings(settings, 1024, dimension=1024) == []


def test_unknown_backend_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(EMBEDDING_BACKEND="gpu")


@pytest.mark.parametrize("threads", [0, MINI_MAX_THREADS + 1])
def test_inprocess_threads_are_bounded(threads):
    with pytest.raises(ValidationError):
        make_settings(INPROCESS_EMBED_THREADS=threads)


def test_inprocess_threads_accept_the_pool_ceiling():
    """With tuning off this is the count both resident pools are built with."""
    settings = make_settings(INPROCESS_EMBED_THREADS=MINI_MAX_THREADS)
    assert settings.inprocess_embed_threads == MINI_MAX_THREADS


def test_inprocess_model_dir_is_read_from_the_environment_alias():
    settings = make_settings(INPROCESS_MODEL_DIR="/opt/model")

    assert settings.inprocess_model_dir == Path("/opt/model")


def test_standard_query_defaults_keep_the_configured_rerank():
    standard = make_settings(QUERY_DEFAULT_RERANK="true")

    request = QueryRequest(collection_name="c", query="q").apply_defaults(standard)

    assert request.rerank is True


def test_query_defaults_use_the_effective_rerank():
    inprocess = make_settings(EMBEDDING_BACKEND="inprocess")

    request = QueryRequest(collection_name="c", query="q").apply_defaults(inprocess)

    assert request.rerank is True


def test_sparse_params_keep_none_in_the_standard_profile():
    params = _sparse_vector_params(False, make_settings())

    assert params.modifier == Modifier.NONE


def test_sparse_params_keep_idf_in_the_standard_profile():
    assert _sparse_vector_params(True, make_settings()).modifier == Modifier.IDF


def test_sparse_params_use_idf_in_inprocess():
    params = _sparse_vector_params(False, make_settings(EMBEDDING_BACKEND="inprocess"))

    assert params.modifier == Modifier.IDF


def test_standard_collection_schema_follows_sparse_idf():
    schema = CollectionSchema.from_settings(make_settings(SPARSE_IDF="false"))

    assert schema.sparse_idf is False


def test_inprocess_collection_schema_expects_idf():
    inprocess = make_settings(EMBEDDING_BACKEND="inprocess", SPARSE_IDF="false")

    assert CollectionSchema.from_settings(inprocess).sparse_idf is True


class _RecordingQdrant(_Qdrant):
    """Fake Qdrant that keeps each ``create_vector_name`` config it receives."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vector_name_configs = {}

    async def create_vector_name(self, **kwargs):
        self.vector_name_configs[kwargs["vector_name"]] = kwargs["vector_name_config"]
        return await super().create_vector_name(**kwargs)


async def _run_reindex(settings: Settings, **source_toggles):
    client = _RecordingQdrant([{"text": "one"}, {"text": "two"}], **source_toggles)
    manager = VectorReindexManager()
    started = await manager.start(client, _Embedder(), "docs", settings)
    await _wait_for_worker(manager)
    return client, started


async def test_standard_reindex_preserves_the_source_idf():
    """Characterization: the explicit source toggle wins over SPARSE_IDF."""
    settings = make_settings(SPARSE_IDF="true")

    client, started = await _run_reindex(
        settings,
        source_dense_on_disk=False,
        source_sparse_on_disk=False,
        source_sparse_idf=False,
    )

    sparse = client.last_sparse_vectors_config[started.target_vectors.sparse]
    assert sparse.modifier == Modifier.NONE


async def test_standard_reindex_creates_the_sparse_name_from_sparse_idf():
    """Characterization: ``create_vector_name`` still reads ``SPARSE_IDF``."""
    client, started = await _run_reindex(make_settings(SPARSE_IDF="false"))

    created = client.vector_name_configs[started.target_vectors.sparse]
    assert created.sparse.modifier == Modifier.NONE


async def test_inprocess_reindex_forces_idf_on_the_new_sparse_vector():
    settings = make_settings(EMBEDDING_BACKEND="inprocess", SPARSE_IDF="false")

    client, started = await _run_reindex(
        settings,
        source_dense_on_disk=False,
        source_sparse_on_disk=False,
        source_sparse_idf=False,
    )

    created = client.vector_name_configs[started.target_vectors.sparse]
    sparse = client.last_sparse_vectors_config[started.target_vectors.sparse]
    assert created.sparse.modifier == Modifier.IDF
    assert sparse.modifier == Modifier.IDF


def test_standard_timeout_exempt_paths_are_unchanged():
    assert make_settings().timeout_exempt_paths == STANDARD_EXEMPT_PATHS


def test_points_batch_is_timeout_exempt_only_in_inprocess():
    inprocess = make_settings(EMBEDDING_BACKEND="inprocess")

    assert inprocess.timeout_exempt_paths == STANDARD_EXEMPT_PATHS | {"/points/batch"}
    assert "/points/batch" not in make_settings().timeout_exempt_paths


def test_standard_frontend_config_has_no_rerank_available_key():
    body, payload = _frontend_config(make_settings())

    assert "rerankAvailable" not in body
    assert "sparseIdfRequired" not in body
    assert payload["queryDefaultRerank"] is True


def test_frontend_config_reports_rerank_availability():
    body, payload = _frontend_config(
        make_settings(EMBEDDING_BACKEND="inprocess", QUERY_DEFAULT_RERANK="true")
    )

    assert '"rerankAvailable": true' in body
    assert '"queryDefaultRerank": true' in body
    assert payload["rerankAvailable"] is True
    assert payload["sparseIdfRequired"] is True
