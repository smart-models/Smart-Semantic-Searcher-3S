"""qdrant_check_health aggregates the four monitoring endpoints.

The fixtures below are copies of what the running middleware really answers,
captured from a live stack. An earlier version of this file invented a nested
shape (`qdrant: {"reachable": true}`), which passed every mocked test and then
raised AttributeError against the real service, whose `/health` is flat and
whose counters are named total_requests / rejected_requests.
"""

import json

HEALTH = {
    "status": "healthy",
    "qdrant": "reachable",
    "collections": 1,
    "default_collection": "",
    "embedder": "reachable",
    "embedder_profile": "advanced",
    "embedder_models": {
        "dense": "Qwen/Qwen3-Embedding-0.6B",
        "sparse": "omai-research/milco-650m",
        "colbert": None,
        "reranker": "Qwen/Qwen3-Reranker-0.6B",
    },
}
STATS = {
    "uptime": "0:20:00",
    "uptime_seconds": 1200,
    "total_requests": 42,
    "rejected_requests": 3,
    "collection": "",
}


def arm(routes, *, readyz_status=200):
    routes.add("GET", "/health", body=HEALTH)
    routes.add("GET", "/readyz", status=readyz_status, body={"status": "ready"})
    routes.add("GET", "/livez", body={"status": "alive"})
    routes.add("GET", "/stats", body=STATS)


async def test_markdown_reports_a_single_verdict(call, routes):
    arm(routes)
    out = await call("qdrant_check_health")
    assert out.splitlines()[0].startswith("# ")
    assert "Ready" in out


async def test_markdown_renders_the_real_flat_health_shape(call, routes):
    arm(routes)
    out = await call("qdrant_check_health")
    assert "- **Qdrant**: reachable" in out
    assert "- **Embedder**: reachable" in out
    assert "- **Embedder profile**: advanced" in out
    assert "- **Uptime (s)**: 1200" in out
    assert "- **Requests served**: 42" in out
    assert "- **Requests rejected**: 3" in out


async def test_markdown_lists_the_active_models(call, routes):
    arm(routes)
    out = await call("qdrant_check_health")
    assert "dense=Qwen/Qwen3-Embedding-0.6B" in out
    # colbert is null on the advanced profile and must not render as "None".
    assert "colbert" not in out


async def test_json_format_carries_every_section(call, routes):
    arm(routes)
    payload = json.loads(await call("qdrant_check_health", response_format="json"))
    assert payload["ready"] is True
    assert payload["qdrant"] == "reachable"
    assert payload["embedder_profile"] == "advanced"
    assert payload["collections"] == 1
    assert payload["stats"]["total_requests"] == 42


async def test_not_ready_is_reported_without_raising(call, routes):
    arm(routes, readyz_status=503)
    payload = json.loads(await call("qdrant_check_health", response_format="json"))
    assert payload["ready"] is False


async def test_unhealthy_health_response_keeps_dependency_details(
    call, routes, settings
):
    for _ in range(settings.retry_attempts):
        routes.add(
            "GET", "/health", status=503, body={**HEALTH, "qdrant": "unreachable"}
        )
    routes.add("GET", "/livez", body={"status": "alive"})
    routes.add("GET", "/readyz", status=503, body={"status": "not_ready"})
    routes.add("GET", "/stats", body=STATS)
    result = await call("qdrant_check_health", response_format="json")
    assert not result.is_error
    payload = json.loads(result)
    assert payload["ready"] is False
    assert payload["qdrant"] == "unreachable"


# The mini profile's /health: an in-process dense model, BM25 computed by
# Qdrant, a CPU reranker and no ColBERT model.
MINI_HEALTH = {
    **HEALTH,
    "embedder_profile": "mini",
    "embedder_models": {
        "dense": "microsoft/harrier-oss-v1-270m",
        "sparse": "qdrant/bm25",
        "colbert": None,
        "reranker": "Horizon-Labs/multilingual-reranker-small",
    },
}


def arm_mini(routes, *, readyz_status=200, readyz_body=None):
    body = readyz_body or {
        "status": "ready",
        "qdrant": "reachable",
        "embedder_detail": None,
        "rerank_available": True,
    }
    routes.add("GET", "/health", body=MINI_HEALTH)
    routes.add("GET", "/readyz", status=readyz_status, body=body)
    routes.add("GET", "/livez", body={"status": "alive"})
    routes.add("GET", "/stats", body=STATS)


async def test_mini_profile_with_a_reranker_is_reported(call, routes):
    arm_mini(routes)
    out = await call("qdrant_check_health")
    assert not out.is_error
    assert "- **Embedder profile**: mini" in out
    assert "sparse=qdrant/bm25" in out
    assert "reranker=Horizon-Labs/multilingual-reranker-small" in out
    assert "None" not in out


async def test_mini_profile_reports_that_reranking_is_available(call, routes):
    arm_mini(routes)
    out = await call("qdrant_check_health")
    assert "- **Reranking**: unavailable in this profile" not in out
    arm_mini(routes)
    payload = json.loads(await call("qdrant_check_health", response_format="json"))
    assert payload["embedder_profile"] == "mini"
    assert payload["rerank_available"] is True
    assert payload["embedder_detail"] is None


async def test_mini_readiness_detail_says_why_the_embedder_is_not_ready(
    call, routes, settings
):
    not_ready = {
        "status": "not_ready",
        "qdrant": "reachable",
        "embedder": "unreachable",
        "embedder_detail": "loading",
        "rerank_available": True,
    }
    routes.add("GET", "/health", body=MINI_HEALTH)
    routes.add("GET", "/livez", body={"status": "alive"})
    for _ in range(settings.retry_attempts):
        routes.add("GET", "/readyz", status=503, body=not_ready)
    routes.add("GET", "/stats", body=STATS)
    result = await call("qdrant_check_health")
    assert not result.is_error
    assert "- **Ready**: no" in result
    assert "- **Embedder detail**: loading" in result


async def test_standard_profiles_add_no_mini_fields(call, routes):
    arm(routes)
    out = await call("qdrant_check_health")
    assert "Reranking" not in out
    assert "Embedder detail" not in out
    arm(routes)
    payload = json.loads(await call("qdrant_check_health", response_format="json"))
    assert "rerank_available" not in payload
    assert "embedder_detail" not in payload


async def test_calls_all_four_endpoints(call, routes):
    arm(routes)
    await call("qdrant_check_health")
    called = {request.url.path for request in routes.calls}
    assert called == {"/health", "/readyz", "/livez", "/stats"}
