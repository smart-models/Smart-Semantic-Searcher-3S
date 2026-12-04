"""Fixed constants of the mini profile.

These are module constants, not ``Settings`` fields: pydantic-settings would
let the environment override any field, and none of these values may be
operator-tunable because they define the stored vector space.
"""

from types import MappingProxyType
from typing import Mapping

MINI_PROFILE = "mini"

# FastEmbed id of the fp32 model; the weights are fetched from the ONNX
# repository below at the pinned commit.
MINI_DENSE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
MINI_DENSE_REPOSITORY = "Qdrant/Qwen3-Embedding-0.6B-onnx"
MINI_DENSE_REVISION = "af95f2c416ffe9379369ad64f9113e865db6112c"
MINI_DENSE_FILES = (
    "config.json",
    "onnx/model.onnx",
    "onnx/model.onnx_data",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
MINI_DENSE_DIMENSION = 1024

# Same instruction prompt the ADVANCED profile applies to Qwen3 queries.
MINI_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages "
    "that answer the query\nQuery:"
)
MINI_MAX_TOKENS = 1024
MINI_BATCH_SIZE = 1

BM25_MODEL = "qdrant/bm25"
# Applied by Qdrant to the sparse vector's ``Document`` input. Nested values
# are tuples or plain dicts that this module never mutates; only the top level
# is made read-only.
BM25_OPTIONS: Mapping[str, object] = MappingProxyType(
    {
        "tokenizer": "word",
        "stemmer": {"type": "none"},
        "stopwords": {"languages": (), "custom": ()},
        "ascii_folding": True,
    }
)

# Server-side BM25 arrived in Qdrant 1.15.2 and ``ascii_folding`` in 1.16.0,
# but ``"stemmer": {"type": "none"}`` is accepted only from 1.19.0
# (qdrant/qdrant#9376): an older Qdrant cannot apply BM25_OPTIONS.
MIN_QDRANT_VERSION = (1, 19, 0)
MODEL_MARKER_NAME = ".mini-model-complete"
