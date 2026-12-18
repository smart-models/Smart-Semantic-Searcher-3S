"""Fixed constants of the mini profile.

These are module constants, not ``Settings`` fields: pydantic-settings would
let the environment override any field, and none of these values may be
operator-tunable within a profile.
"""

from types import MappingProxyType
from typing import Mapping

MINI_PROFILE = "mini"

# Id the fp32 model is registered under in FastEmbed; the weights are fetched
# from the ONNX repository below at the pinned commit. Its graph already
# applies the model's last-token pooling and L2 normalization: the single
# output ``sentence_embedding`` is the finished vector.
MINI_DENSE_MODEL = "microsoft/harrier-oss-v1-270m"
MINI_DENSE_REPOSITORY = "onnx-community/harrier-oss-v1-270m-ONNX"
MINI_DENSE_REVISION = "d59c919d0159aea2c19ed7d04288fcdd048d0f9c"
MINI_DENSE_FILES = (
    "config.json",
    "onnx/model.onnx",
    "onnx/model.onnx_data",
    "tokenizer.json",
    "tokenizer_config.json",
)
MINI_DENSE_ONNX_FILE = "onnx/model.onnx"
MINI_DENSE_ONNX_OUTPUT = "sentence_embedding"
MINI_DENSE_DIMENSION = 640
MINI_PAD_TOKEN = "<pad>"

# The model's own ``web_search_query`` prompt (config_sentence_transformers.json
# of microsoft/harrier-oss-v1-270m), trailing space included.
MINI_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages "
    "that answer the query\nQuery: "
)
MINI_MAX_TOKENS = 1024
MINI_BATCH_SIZE = 1
# Ceiling of each ONNX Runtime thread pool, with tuning on or off. Both models
# stay loaded, each pool holding about this many threads, and the middleware
# runs under ``pids_limit: 100``: two larger pools leave the API no threads.
# Settings, the init container and the tuner all enforce it.
MINI_MAX_THREADS = 32

MINI_RERANKER_MODEL = "Horizon-Labs/multilingual-reranker-small"
MINI_RERANKER_REVISION = "71cee4be46041e0d204350b57189e5903fe735e1"
MINI_RERANKER_ONNX_FILE = "onnx/model_quantized.onnx"
MINI_RERANKER_FILES = (MINI_RERANKER_ONNX_FILE, "tokenizer.json", "LICENSE", "NOTICE")
MINI_RERANKER_MAX_TOKENS = 384
MINI_RERANKER_DIR = "reranker"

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
