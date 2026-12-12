"""Tests for the health probe in local (in-process embedder) mode."""

from types import SimpleNamespace

import pytest

from qdrant_middleware.inprocess.contract import build_mini_contract
from qdrant_middleware.inprocess.profile import (
    BM25_MODEL,
    MINI_DENSE_MODEL,
    MINI_RERANKER_MODEL,
)
from qdrant_middleware.schemas.embedding_contract import EmbeddingContract
from qdrant_middleware.services import health_probe as hp


class FakeLocalEmbedder:
    """Local embedder double exposing the two attributes the probe reads."""

    def __init__(self, ready=True, load_error=None):
        self.ready = ready
        self.load_error = load_error


class FakeQdrant:
    """Qdrant double with a configurable ``info()`` answer."""

    def __init__(self, version="1.20.0", error=None):
        self.version = version
        self.error = error
        self.info_calls = 0

    async def get_collections(self):
        return SimpleNamespace(collections=[1])

    async def info(self):
        self.info_calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(title="qdrant", version=self.version, commit=None)


def _probe(qdrant, local):
    return hp.HealthProbe(qdrant, 60, embedder_url=None, local_embedder=local)


async def test_probe_reports_the_mini_profile_and_reranker():
    probe = _probe(FakeQdrant("1.20.0"), FakeLocalEmbedder())

    await probe.probe_once()

    assert probe.reachable is True
    assert probe.embedder_reachable is True
    assert probe.embedder_profile == "mini"
    assert probe.embedder_models == {
        "dense": MINI_DENSE_MODEL,
        "sparse": BM25_MODEL,
        "colbert": None,
        "reranker": MINI_RERANKER_MODEL,
    }
    assert probe.embedder_detail is None
    assert probe.qdrant_version == "1.20.0"


async def test_probe_caches_the_contract_in_the_shape_the_http_path_does():
    probe = _probe(FakeQdrant(), FakeLocalEmbedder())

    await probe.probe_once()

    assert isinstance(probe.embedder_contract, dict)
    assert probe.embedder_contract == build_mini_contract().model_dump(mode="json")
    assert EmbeddingContract.model_validate(probe.embedder_contract) == (
        build_mini_contract()
    )


async def test_probe_reports_loading_while_the_model_loads():
    probe = _probe(FakeQdrant(), FakeLocalEmbedder(ready=False))

    await probe.probe_once()

    assert probe.embedder_reachable is False
    assert probe.embedder_detail == "loading"
    assert probe.embedder_profile == "mini"


async def test_probe_reports_the_load_error():
    local = FakeLocalEmbedder(ready=False, load_error="model not prepared: run it")
    probe = _probe(FakeQdrant(), local)

    await probe.probe_once()

    assert probe.embedder_reachable is False
    assert probe.embedder_detail == "model not prepared: run it"


@pytest.mark.parametrize("version", ["1.15.2", "1.18.2"])
async def test_probe_flags_a_qdrant_older_than_1_19_0(version):
    # 1.19.0 is the first release that accepts the stemmer "none" option.
    probe = _probe(FakeQdrant(version), FakeLocalEmbedder())

    await probe.probe_once()

    assert probe.embedder_reachable is False
    assert probe.embedder_detail == (
        f"Qdrant {version} is older than 1.19.0: server-side BM25 is unavailable"
    )


async def test_probe_accepts_exactly_1_19_0():
    probe = _probe(FakeQdrant("1.19.0"), FakeLocalEmbedder())

    await probe.probe_once()

    assert probe.embedder_reachable is True
    assert probe.embedder_detail is None


async def test_probe_flags_an_unreadable_qdrant_version():
    probe = _probe(FakeQdrant("latest"), FakeLocalEmbedder())

    await probe.probe_once()

    assert probe.embedder_reachable is False
    assert probe.embedder_detail == (
        "Qdrant version could not be read: server-side BM25 needs 1.19.0 or later"
    )


async def test_probe_survives_qdrant_info_raising_and_logs_no_secret(caplog):
    qdrant = FakeQdrant(error=RuntimeError("secret-api-key leaked"))
    probe = _probe(qdrant, FakeLocalEmbedder())

    with caplog.at_level("WARNING"):
        await probe.probe_once()

    assert probe.qdrant_version is None
    assert probe.embedder_reachable is False
    assert probe.embedder_detail.startswith("Qdrant version could not be read")
    assert any("Qdrant version" in record.getMessage() for record in caplog.records)
    assert "secret-api-key" not in caplog.text


async def test_standard_probe_never_calls_qdrant_info():
    qdrant = FakeQdrant()
    probe = hp.HealthProbe(qdrant, 60, embedder_url=None)

    await probe.probe_once()

    assert qdrant.info_calls == 0
    assert probe.qdrant_version is None
    assert probe.embedder_detail is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.20.0", (1, 20, 0)),
        ("v1.15.2", (1, 15, 2)),
        ("1.16.0-dev", (1, 16, 0)),
        (" 1.15.2 ", (1, 15, 2)),
        (None, None),
        ("", None),
        ("latest", None),
        ("None", None),
    ],
)
def test_parse_qdrant_version(raw, expected):
    assert hp.parse_qdrant_version(raw) == expected
