"""Tests for the monitoring endpoints (livez, readyz, health, stats, metrics)."""

from fastapi.testclient import TestClient

from qdrant_middleware.core.config import Settings
from qdrant_middleware.main import create_app


def test_livez_does_not_require_qdrant_client():
    settings = Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
    )
    app = create_app(settings)

    response = TestClient(app).get("/livez")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readyz_uses_cached_probe_state():
    settings = Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
    )
    app = create_app(settings)
    app.state.health_probe = type(
        "Probe",
        (),
        {"reachable": True, "embedder_reachable": True, "collections": 3},
    )()

    response = TestClient(app).get("/readyz")

    assert response.status_code == 200
    assert response.json()["qdrant"] == "reachable"


def _probe(**attrs):
    return type("Probe", (), attrs)()


def _authenticated_app(bind_host):
    settings = Settings(
        _env_file=None,
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="monitor-token:ops",
        MIDDLEWARE_BIND_HOST=bind_host,
    )
    app = create_app(settings)
    app.state.health_probe = _probe(
        reachable=True, collections=1, embedder_reachable=True
    )
    return app


def test_monitoring_needs_the_token_off_loopback_except_livez():
    """A private publish must not hand collection names and counters to anyone."""
    client = TestClient(_authenticated_app("10.10.141.10"))

    assert client.get("/livez").status_code == 200
    for path in ("/health", "/readyz", "/stats", "/metrics"):
        assert client.get(path).status_code == 401, path
        authorized = client.get(path, headers={"Authorization": "Bearer monitor-token"})
        assert authorized.status_code == 200, path


def test_monitoring_stays_public_on_loopback():
    client = TestClient(_authenticated_app("127.0.0.1"))

    for path in ("/livez", "/health", "/readyz", "/stats", "/metrics"):
        assert client.get(path).status_code == 200, path


def test_health_reports_embedder_reachable_with_models():
    settings = Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
    )
    app = create_app(settings)
    app.state.health_probe = _probe(
        reachable=True,
        collections=2,
        embedder_reachable=True,
        embedder_profile="bge-m3",
        embedder_models={
            "dense": "BAAI/bge-m3",
            "sparse": "BAAI/bge-m3",
            "colbert": None,
            "reranker": "BAAI/bge-reranker-v2-m3",
        },
    )

    body = TestClient(app).get("/health").json()

    assert body["embedder"] == "reachable"
    assert body["embedder_profile"] == "bge-m3"
    assert body["embedder_models"]["reranker"] == "BAAI/bge-reranker-v2-m3"


def test_health_reports_embedder_unreachable():
    settings = Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
    )
    app = create_app(settings)
    app.state.health_probe = _probe(
        reachable=True,
        collections=0,
        embedder_reachable=False,
        embedder_profile=None,
        embedder_models=None,
    )

    response = TestClient(app).get("/health")
    body = response.json()

    assert response.status_code == 503
    assert body["status"] == "unhealthy"
    assert body["embedder"] == "unreachable"
    assert "embedder_models" not in body


def _unhealthy_body(backend, **probe_attrs):
    """Return the 503 /health body for ``backend`` with the given probe state."""
    settings = Settings(
        _env_file=None,
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
        EMBEDDING_BACKEND=backend,
    )
    app = create_app(settings)
    app.state.health_probe = _probe(collections=0, **probe_attrs)

    response = TestClient(app).get("/health")

    assert response.status_code == 503
    return response.json()


def test_health_detail_names_smart_embedder_for_the_standard_backend():
    body = _unhealthy_body("smart-embedder", reachable=True, embedder_reachable=False)

    assert body["detail"] == "Smart Embedder unreachable."


def test_health_detail_names_both_services_for_the_standard_backend():
    body = _unhealthy_body("smart-embedder", reachable=False, embedder_reachable=False)

    assert body["detail"] == "Qdrant and Smart Embedder unreachable."


def test_health_detail_ignores_embedder_detail_for_the_standard_backend():
    body = _unhealthy_body(
        "smart-embedder",
        reachable=True,
        embedder_reachable=False,
        embedder_detail="loading",
    )

    assert body["detail"] == "Smart Embedder unreachable."


def test_health_detail_names_the_in_process_embedder_and_its_reason():
    body = _unhealthy_body(
        "inprocess",
        reachable=True,
        embedder_reachable=False,
        embedder_detail="loading",
    )

    assert body["detail"] == (
        "in-process embedder unreachable. Embedder detail: loading"
    )
    assert "Smart Embedder" not in body["detail"]


def test_health_detail_for_the_in_process_embedder_without_a_reason():
    body = _unhealthy_body(
        "inprocess", reachable=False, embedder_reachable=False, embedder_detail=None
    )

    assert body["detail"] == "Qdrant and in-process embedder unreachable."


def test_readyz_requires_qdrant_and_embedder():
    settings = Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
    )
    app = create_app(settings)
    app.state.health_probe = _probe(
        reachable=True,
        collections=3,
        embedder_reachable=False,
    )

    response = TestClient(app).get("/readyz")

    assert response.status_code == 503
    assert response.json()["qdrant"] == "reachable"
    assert response.json()["embedder"] == "unreachable"


def test_health_tolerates_probe_without_embedder_attrs():
    settings = Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
    )
    app = create_app(settings)
    app.state.health_probe = _probe(reachable=False)

    response = TestClient(app).get("/health")

    assert response.status_code == 503
    assert response.json()["embedder"] == "unknown"


def test_shutdown_guard_counts_toward_rejected_requests():
    """A shutdown-guard 503 is counted in rejected_requests.

    Regression for M2 (docs/audit-monitoring-endpoints-2026-07.md): this 503
    used to bypass the counter entirely, unlike the auth/rate-limit/body-size
    rejection paths.
    """
    settings = Settings(
        QDRANT_API_HOST="127.0.0.1",
        MIDDLEWARE_API_TOKENS="",
        MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL=True,
    )
    app = create_app(settings)
    app.state.runtime.is_shutting_down = True

    response = TestClient(app).get("/stats")

    assert response.status_code == 503
    assert response.json() == {"detail": "Server is shutting down"}
    assert app.state.runtime.stats.rejected_requests == 1
