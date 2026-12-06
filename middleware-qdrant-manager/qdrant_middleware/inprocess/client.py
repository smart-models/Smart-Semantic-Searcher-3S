"""In-process embedder for the CPU-only mini profile.

Drop-in replacement for :class:`qdrant_middleware.clients.embedder.EmbedderClient`:
the dense vector comes from a FastEmbed ONNX model running inside the
middleware process, and the sparse side is handed to Qdrant as a BM25
``Document`` that Qdrant tokenizes itself.

``fastembed`` and ``tokenizers`` are imported only inside the model factory, which
runs in the mini profile alone: the standard image does not ship them, and the
app factory imports this module in every profile.
"""

import asyncio
import contextlib
import logging
import math
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence, TypeVar

import anyio.to_thread
from fastapi import HTTPException
from qdrant_client.models import Document

from qdrant_middleware import __version__
from qdrant_middleware.clients.embedder import EmbeddingResult, RerankResult
from qdrant_middleware.core.config import Settings
from qdrant_middleware.inprocess.bootstrap import model_path, read_marker
from qdrant_middleware.inprocess.contract import build_mini_contract
from qdrant_middleware.inprocess.profile import (
    BM25_MODEL,
    BM25_OPTIONS,
    MINI_BATCH_SIZE,
    MINI_DENSE_DIMENSION,
    MINI_DENSE_FILES,
    MINI_DENSE_MODEL,
    MINI_DENSE_ONNX_FILE,
    MINI_DENSE_ONNX_OUTPUT,
    MINI_DENSE_REPOSITORY,
    MINI_DENSE_REVISION,
    MINI_MAX_TOKENS,
    MINI_PAD_TOKEN,
    MINI_QUERY_PROMPT,
)
from qdrant_middleware.schemas.embedding_contract import EmbedderContractInfo

logger = logging.getLogger(__name__)

NOT_PREPARED_MESSAGE = "model not prepared: run the middleware-init-mini container"
RERANK_UNAVAILABLE_MESSAGE = "Reranking is not available in the mini profile."


class DenseModel(Protocol):
    """The slice of FastEmbed's ``TextEmbedding`` this module relies on."""

    def embed(self, texts: list[str], batch_size: int) -> Iterable[Sequence[float]]:
        """Yield one dense vector per text."""
        ...


ModelFactory = Callable[[Path, int], DenseModel]
_Result = TypeVar("_Result")


def _load_mini_tokenizer(model_dir: Path) -> Any:
    """Load the model's ``tokenizer.json``, truncating at ``MINI_MAX_TOKENS``.

    The tokenizer's own post-processor adds ``<bos>`` and ``<eos>``; truncation
    keeps both, so the last token the model pools is always ``<eos>``.

    Args:
        model_dir: Directory holding the downloaded model files.

    Returns:
        A ``tokenizers.Tokenizer`` that truncates and pads on the right.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MINI_MAX_TOKENS, direction="right")
    tokenizer.enable_padding(
        direction="right",
        pad_id=tokenizer.token_to_id(MINI_PAD_TOKEN),
        pad_token=MINI_PAD_TOKEN,
    )
    return tokenizer


def _default_model_factory(path: Path, threads: int) -> DenseModel:
    """Load the pinned model with FastEmbed, offline and on CPU only.

    FastEmbed does not ship this model, so it runs as a FastEmbed custom
    model whose ONNX output, ``sentence_embedding``, is already pooled. The
    subclass replaces only FastEmbed's tokenizer loader: that loader takes
    its truncation limit from ``tokenizer_config.json``, whose
    ``model_max_length`` is the transformers placeholder ``1e30``, and
    refuses to load. ``CustomTextEmbedding`` and its ``_load_tokenizer`` hook
    are not documented API; the ``fastembed`` pin in requirements protects
    them.

    Args:
        path: Directory holding the downloaded model files.
        threads: ONNX Runtime intra-op thread count.

    Returns:
        An embedding model whose tokenizer truncates at ``MINI_MAX_TOKENS``.

    Raises:
        ImportError: FastEmbed is not installed in this image.
    """
    from fastembed.common.model_description import (
        DenseModelDescription,
        ModelSource,
        PoolingType,
    )
    from fastembed.text.custom_text_embedding import (
        CustomTextEmbedding,
        PostprocessingConfig,
    )

    class MiniDenseEmbedding(CustomTextEmbedding):
        """FastEmbed's custom-model runner, registered for the mini model only."""

        SUPPORTED_MODELS = [
            DenseModelDescription(
                model=MINI_DENSE_MODEL,
                sources=ModelSource(hf=MINI_DENSE_REPOSITORY),
                model_file=MINI_DENSE_ONNX_FILE,
                description="Dense model of the mini profile",
                license="mit",
                size_in_GB=1.1,
                additional_files=[
                    name for name in MINI_DENSE_FILES if name.endswith(".onnx_data")
                ],
                dim=MINI_DENSE_DIMENSION,
            )
        ]
        POSTPROCESSING_MAPPING = {
            MINI_DENSE_MODEL: PostprocessingConfig(
                pooling=PoolingType.DISABLED,
                normalization=True,
                output_name=MINI_DENSE_ONNX_OUTPUT,
            )
        }

        def _load_tokenizer(self, model_dir: Path) -> None:
            """Use this module's tokenizer instead of FastEmbed's loader."""
            self.tokenizer = _load_mini_tokenizer(model_dir)
            self.special_token_to_id = {}

    return MiniDenseEmbedding(
        MINI_DENSE_MODEL,
        specific_model_path=str(path),
        local_files_only=True,
        providers=["CPUExecutionProvider"],
        threads=threads,
    )


class _InferenceGate:
    """Let one model call run at a time, with waiting searches served first.

    The gate passes to the next caller when the worker thread finishes, not
    when its caller stops waiting: a cancelled caller (a request timeout, a
    dropped connection) cannot let a second inference start beside one that
    is still running. Waiting searches always go before waiting ingest
    blocks, so a steady stream of searches can hold an ingest back.
    """

    def __init__(self) -> None:
        """Start free, with no waiters."""
        self._busy = False
        self._queries: deque[asyncio.Future[None]] = deque()
        self._documents: deque[asyncio.Future[None]] = deque()

    async def run(
        self, func: Callable[..., _Result], *args: object, priority: bool
    ) -> _Result:
        """Run ``func(*args)`` in a worker thread once the gate is free.

        Args:
            func: Blocking callable to run.
            *args: Its positional arguments.
            priority: ``True`` for a search, which overtakes waiting blocks.

        Returns:
            What ``func`` returned.
        """
        await self.acquire(priority=priority)
        try:
            worker = asyncio.get_running_loop().run_in_executor(None, func, *args)
        except BaseException:
            self.release()
            raise
        worker.add_done_callback(lambda _: self.release())
        # A cancelled caller leaves the worker running; its done callback
        # still releases the gate, and only then can the next call start.
        return await asyncio.shield(worker)

    async def acquire(self, *, priority: bool) -> None:
        """Wait for the gate, queued as a search or as an ingest block."""
        if not self._busy:
            self._busy = True
            return
        waiter = asyncio.get_running_loop().create_future()
        queue = self._queries if priority else self._documents
        queue.append(waiter)
        try:
            await waiter
        except asyncio.CancelledError:
            if waiter.done() and not waiter.cancelled():
                # Granted just before the cancellation: pass the gate on.
                self.release()
            else:
                with contextlib.suppress(ValueError):
                    queue.remove(waiter)
            raise

    def release(self) -> None:
        """Hand the gate to the next waiter, searches first, or free it."""
        for queue in (self._queries, self._documents):
            while queue:
                waiter = queue.popleft()
                if not waiter.done():
                    waiter.set_result(None)
                    return
        self._busy = False


def _as_float_list(vector: Sequence[float]) -> list[float]:
    """Convert a numpy array or any float sequence to a plain ``list[float]``."""
    tolist = getattr(vector, "tolist", None)
    values = tolist() if callable(tolist) else vector
    return [float(value) for value in values]


class InProcessEmbedder:
    """Embed text inside the middleware process with FastEmbed and BM25."""

    def __init__(
        self, settings: Settings, *, model_factory: ModelFactory | None = None
    ) -> None:
        """Create the embedder without loading anything.

        Args:
            settings: Runtime settings; the model directory and thread count
                come from ``inprocess_model_dir`` and ``inprocess_embed_threads``.
            model_factory: Replacement for the FastEmbed loader, called as
                ``factory(model_path, threads)`` in a worker thread.
        """
        self._model_dir = settings.inprocess_model_dir
        self._threads = settings.inprocess_embed_threads
        self._factory: ModelFactory = model_factory or _default_model_factory
        self._model: DenseModel | None = None
        self._load_error: str | None = None
        self._load_task: asyncio.Task[None] | None = None
        self._closed = False
        # Taken per block of ``MINI_BATCH_SIZE`` texts: a search waits for the
        # block already running and for the searches queued before it.
        self._gate = _InferenceGate()
        self._contract = build_mini_contract()

    @property
    def ready(self) -> bool:
        """Whether the model is loaded and ``embed`` can serve requests."""
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        """Why loading failed, or ``None`` while loading or after success."""
        return self._load_error

    def start_loading(self) -> None:
        """Start loading the model in the background; later calls do nothing.

        Must be called from inside a running event loop.
        """
        if self._load_task is not None:
            return
        self._load_task = asyncio.get_running_loop().create_task(self._load())

    async def _load(self) -> None:
        """Check the marker, then build the model in a worker thread."""
        try:
            if read_marker(self._model_dir) != MINI_DENSE_REVISION:
                logger.warning(NOT_PREPARED_MESSAGE)
                self._load_error = NOT_PREPARED_MESSAGE
                return
            model = await anyio.to_thread.run_sync(
                self._factory,
                model_path(self._model_dir),
                self._threads,
                abandon_on_cancel=True,
            )
        except Exception as exc:
            logger.exception("Loading the mini embedding model failed")
            self._load_error = f"failed to load the mini model: {exc}"
            return
        if not self._closed:
            self._model = model

    async def embed(
        self, texts: list[str], *, input_type: str = "document"
    ) -> list[EmbeddingResult]:
        """Embed ``texts`` into dense vectors and BM25 documents.

        Args:
            texts: Texts to embed.
            input_type: ``query`` prepends the dense query prompt; any other
                value embeds the text as it is. BM25 never sees the prompt.

        Returns:
            One result per text, in order.

        Raises:
            HTTPException: 503 while the model loads or after a failed load,
                502 when the model returns a vector of the wrong size.
        """
        if not texts:
            return []
        model = self._model
        if model is None:
            if self._load_error is not None:
                raise HTTPException(
                    503,
                    {"code": "embedder_unavailable", "message": self._load_error},
                )
            raise HTTPException(
                503,
                {
                    "code": "embedder_loading",
                    "message": "The embedding model is still loading.",
                },
            )
        is_query = input_type == "query"
        prompt = MINI_QUERY_PROMPT if is_query else ""
        dense_inputs = [prompt + text for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(dense_inputs), MINI_BATCH_SIZE):
            block = dense_inputs[start : start + MINI_BATCH_SIZE]
            vectors.extend(
                await self._gate.run(self._embed_block, model, block, priority=is_query)
            )
        return [
            EmbeddingResult(
                dense=vector,
                sparse=Document(
                    text=text, model=BM25_MODEL, options=dict(BM25_OPTIONS)
                ),
                contract_fingerprint=self._contract.fingerprint,
                dense_model_name=MINI_DENSE_MODEL,
                sparse_model_name=BM25_MODEL,
            )
            for text, vector in zip(texts, vectors)
        ]

    @staticmethod
    def _embed_block(model: DenseModel, block: list[str]) -> list[list[float]]:
        """Run the model on one block in a worker thread and validate it."""
        vectors = [
            _as_float_list(vector)
            for vector in model.embed(block, batch_size=MINI_BATCH_SIZE)
        ]
        if len(vectors) != len(block) or any(
            len(vector) != MINI_DENSE_DIMENSION for vector in vectors
        ):
            raise HTTPException(502, "dense dimension mismatch")
        # Same rule as the Smart Embedder client: a NaN or infinite component
        # would be stored and silently break similarity, so fail the request.
        if any(not math.isfinite(value) for vector in vectors for value in vector):
            raise HTTPException(502, "invalid dense vector")
        return vectors

    async def rerank(
        self, query: str, passages: list[str], normalize: bool = False
    ) -> list[RerankResult]:
        """Refuse: the mini profile has no reranker.

        Raises:
            HTTPException: Always, with 422 and code ``rerank_unavailable``.
        """
        raise HTTPException(
            422,
            {"code": "rerank_unavailable", "message": RERANK_UNAVAILABLE_MESSAGE},
        )

    async def get_embedding_contract(self) -> EmbedderContractInfo:
        """Return the fixed contract of the mini profile, without a reranker."""
        return EmbedderContractInfo(
            contract=self._contract,
            server_version=f"middleware-inprocess/{__version__}",
            reranker=None,
        )

    async def close(self) -> None:
        """Cancel a pending load and drop the model.

        A load thread that is still running is abandoned; its result is
        discarded.
        """
        self._closed = True
        task = self._load_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._model = None
