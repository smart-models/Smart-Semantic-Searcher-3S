"""Tests for the mini profile constants and its embedding contract."""

import hashlib
import json

import pytest
from qdrant_client import models

from qdrant_middleware.inprocess import contract as contract_module
from qdrant_middleware.inprocess.contract import (
    build_mini_contract,
    canonical_fingerprint,
)
from qdrant_middleware.inprocess.profile import (
    BM25_OPTIONS,
    MINI_DENSE_REVISION,
    MINI_QUERY_PROMPT,
)


@pytest.fixture
def fresh_contract_cache():
    """Clear the cached contract before and after, even on test failure."""
    build_mini_contract.cache_clear()
    try:
        yield
    finally:
        build_mini_contract.cache_clear()


def test_canonical_fingerprint_matches_smart_embedder_byte_format():
    assert canonical_fingerprint({"b": [1, 2], "a": 1}) == (
        "sha256:" + hashlib.sha256(b'{"a":1,"b":[1,2]}').hexdigest()
    )


def test_mini_contract_identifies_the_mini_vector_space():
    contract = build_mini_contract()
    assert contract.schema_version == 1
    assert contract.profile == "mini"
    assert contract.dense.model == "onnx-community/harrier-oss-v1-270m-ONNX"
    assert contract.dense.revision == MINI_DENSE_REVISION
    assert contract.dense.dimension == 640
    assert contract.dense.normalization == "qdrant_cosine"
    assert contract.sparse.model == "qdrant/bm25"
    assert contract.sparse.revision is None
    assert contract.sparse.encoding == "qdrant_bm25:" + json.dumps(
        dict(BM25_OPTIONS), sort_keys=True, separators=(",", ":")
    )


def test_mini_fingerprint_is_stable():
    assert build_mini_contract().fingerprint == build_mini_contract().fingerprint


def test_mini_fingerprint_changes_when_bm25_options_change(
    monkeypatch, fresh_contract_cache
):
    before = build_mini_contract().fingerprint
    build_mini_contract.cache_clear()
    monkeypatch.setattr(contract_module, "BM25_OPTIONS", {"k": 1.5})
    assert build_mini_contract().fingerprint != before


def test_mini_query_prompt_is_the_models_web_search_prompt():
    # Verbatim from config_sentence_transformers.json, trailing space included.
    assert MINI_QUERY_PROMPT == (
        "Instruct: Given a web search query, retrieve relevant passages "
        "that answer the query\nQuery: "
    )


def test_bm25_options_are_a_valid_qdrant_bm25_config():
    # Qdrant ignora in silenzio le chiavi sconosciute; il modello client no
    # (extra="forbid"): un refuso in BM25_OPTIONS fa fallire questo test.
    models.Bm25Config.model_validate(dict(BM25_OPTIONS))


def test_bm25_tokenizer_keeps_digits():
    assert BM25_OPTIONS["tokenizer"] == "word"


def test_bm25_options_are_immutable():
    with pytest.raises(TypeError):
        BM25_OPTIONS["tokenizer"] = "prefix"  # type: ignore[index]
