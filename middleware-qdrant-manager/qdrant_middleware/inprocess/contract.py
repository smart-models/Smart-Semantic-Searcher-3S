"""Embedding contract of the mini profile and its SHA-256 fingerprint."""

import hashlib
import json
from collections.abc import Mapping
from functools import cache
from typing import Any

from qdrant_middleware.inprocess.profile import (
    BM25_MODEL,
    BM25_OPTIONS,
    MINI_DENSE_DIMENSION,
    MINI_DENSE_REPOSITORY,
    MINI_DENSE_REVISION,
    MINI_PROFILE,
)
from qdrant_middleware.schemas.embedding_contract import EmbeddingContract

CONTRACT_SCHEMA_VERSION = 1


def canonical_fingerprint(compatibility: Mapping[str, Any]) -> str:
    """Return ``sha256:<hex>`` of the compact, key-sorted JSON of a mapping.

    The bytes match Smart Embedder's ``orjson`` output with ``OPT_SORT_KEYS``,
    so equal contracts get equal fingerprints across both services.
    """
    canonical = json.dumps(
        compatibility, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


@cache
def build_mini_contract() -> EmbeddingContract:
    """Build the validated embedding contract of the mini profile (cached)."""
    bm25_options = json.dumps(dict(BM25_OPTIONS), sort_keys=True, separators=(",", ":"))
    compatibility = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "profile": MINI_PROFILE,
        "dense": {
            "model": MINI_DENSE_REPOSITORY,
            "revision": MINI_DENSE_REVISION,
            "dimension": MINI_DENSE_DIMENSION,
            "normalization": "qdrant_cosine",
        },
        "sparse": {
            "model": BM25_MODEL,
            "revision": None,
            "encoding": f"qdrant_bm25:{bm25_options}",
        },
    }
    return EmbeddingContract.model_validate(
        {**compatibility, "fingerprint": canonical_fingerprint(compatibility)}
    )
