"""Tests for transient Qdrant error classification (is_transient_qdrant)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException

from qdrant_middleware.repositories.qdrant_collections import (
    is_transient_qdrant,
    is_transient_qdrant_read,
    list_collections,
)


def test_transport_error_is_transient():
    assert is_transient_qdrant(httpx.ConnectError("boom")) is True


def test_value_error_is_not_transient():
    assert is_transient_qdrant(ValueError("bad input")) is False


async def test_read_retries_wrapped_disconnect_without_extending_write_retries():
    disconnect = ResponseHandlingException(httpx.RemoteProtocolError("disconnected"))
    assert not is_transient_qdrant(disconnect)
    assert not is_transient_qdrant_read(ResponseHandlingException(ValueError("decode")))
    client = AsyncMock()
    client.get_collections.side_effect = [disconnect, ["example"]]
    settings = SimpleNamespace(retry_max_attempts=2, retry_base_delay=0)
    assert await list_collections(client, settings) == ["example"]
    assert client.get_collections.await_count == 2
