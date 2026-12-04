"""Choose the embedder implementation for the configured backend."""

from qdrant_middleware.clients.embedder import EmbedderClient
from qdrant_middleware.core.config import Settings
from qdrant_middleware.inprocess.client import InProcessEmbedder


def create_embedder(settings: Settings) -> EmbedderClient | InProcessEmbedder:
    """Return the embedder for ``settings.embedding_backend``.

    Args:
        settings: Runtime settings.

    Returns:
        An :class:`InProcessEmbedder` for the ``inprocess`` backend, otherwise
        the HTTP :class:`EmbedderClient`. The in-process embedder is returned
        idle: the caller starts its model load from a running event loop.
    """
    if settings.embedding_backend == "inprocess":
        return InProcessEmbedder(settings)
    return EmbedderClient(settings)
