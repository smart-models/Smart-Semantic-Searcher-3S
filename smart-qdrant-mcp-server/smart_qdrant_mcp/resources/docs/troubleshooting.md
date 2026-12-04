# Troubleshooting

This table is keyed by what an agent actually sees in a tool's return
text, not by HTTP status codes — every row below maps directly to a
message `describe_error` produces, plus every refusal this MCP server
issues itself before any HTTP call is made. Every one of these arrives with
the tool call's `is_error` flag set to `true`, so a client checking that
flag (rather than pattern-matching the text) can tell the failure apart
from a genuine answer.

Every one of those self-issued refusals returns the same clean
`Error: ...` sentence, never the MCP SDK's own validation-error envelope
(`"Error executing tool ...: 1 validation error ..."`, with a
`pydantic.dev` URL). Only ordinary shape and type mistakes — a missing
required field, a value outside its allowed range, an unrecognised enum
member — still surface as that raw envelope; every cross-field business
rule listed below is raised as a guardrail refusal instead, specifically so
its message is not buried in framework noise.

One row below is an exception to that pattern: a request can be rejected by
the streamable-HTTP transport before any tool call is even attempted, so it
carries no `is_error` flag, no JSON-RPC envelope, and no `Error:` prefix. It
is marked as such where it appears.

## Middleware-reported errors

| What you see | What it means | What to call next |
|---|---|---|
| `Error: invalid request — <field>: <reason>` | The request failed validation (400 or 422) before the middleware attempted anything — a bad filter shape, wrong type, out-of-range value; a `qdrant_search` paging or rerank bound (`rerank_top_k cannot exceed candidate_limit`, `offset N needs candidate_limit >= M`); or, for `qdrant_ingest_file`, a `file_path` not yet staged under the middleware's `data/` directory (`File not found: <path>`) or larger than `INGEST_MAX_FILE_BYTES` (`File too large`). | Fix the named field and resend. For filter-shaped input, check `docs://reference/filters`; for a paging bound, raise `candidate_limit` or lower `offset`; for a missing staged file, read `docs://workflows/ingest`. |
| `Error: invalid request — '<key>' has no payload index that can serve this filter (it needs type <types>): ...` | Qdrant strict mode, on for every collection, refused a filter in a search, count, scroll, facet or filter-addressed write. Either `<key>` has no index, or it has one of another type and the filter's value type is wrong for it (an integer `match` on a `keyword` index). | `qdrant_list_payload_indexes`. No index: `qdrant_create_payload_index` with one of `<types>`, then resend. Indexed with another type: fix the filter value, not the index. |
| `Error: invalid request (rerank_unavailable) — Reranking is not available in the mini profile. ...` | The stack runs the CPU-only `mini` profile, which has no reranker, and `qdrant_search` sent `rerank=true` (422). | Resend without `rerank` (omit it or set it to false); `rerank_top_k` and `rerank_normalize` change nothing there. `qdrant_check_health` reports `rerank_available: false` under this profile. |
| `Error: invalid request (sparse_idf_required) — The mini profile computes BM25 in Qdrant, which needs the IDF modifier. ...` | Under `mini`, `qdrant_create_collection` or `qdrant_update_schema_toggles` sent `sparse_idf=false` (422): Qdrant computes the BM25 sparse vector there, and BM25 needs the IDF modifier. | Resend with `sparse_idf=true`. |
| `Error: invalid request — key '<field>' cannot be faceted: ...` | `qdrant_facet_points` named a field with no payload index, or one whose schema cannot match values (`float`, `geo`, `text`). | `qdrant_list_payload_indexes`, then `qdrant_create_payload_index` with `keyword`, `integer`, `bool` or `uuid`. |
| `Error: not found — ...` | The named collection or point does not exist. | `qdrant_list_collections` to see what actually exists, or `qdrant_read_points` to confirm a point id. |
| `Error: embedding contract mismatch — ...` | The collection's stamped vector contract does not match the currently active embedder profile. | Read `docs://concepts/embedding-contract`, then `qdrant_verify_collection` to see exactly what mismatched. |
| `Error: blocked by an active reindex job — ...` | A running, finalizing or paused reindex job is protecting this collection from mutation; this is deliberate. Pausing keeps the job's checkpoint but does not lift the block. | `qdrant_get_reindex_status` for progress, then wait for the job to finish. Only completion, or a cancel the user has approved (`qdrant_control_reindex` with `action="cancel"`, which abandons its progress), lifts the block. |
| `Error: reindex state conflict — ...` | The current job does not support the requested control action (for example, pause after completion). | Inspect `qdrant_get_reindex_status` before choosing another action. |
| `Error: conflict — ...` | Some other state conflict — for example, a schema toggle update did not take effect as requested. | `qdrant_get_collection` to inspect the collection's actual current state. |
| `Error: rerank capacity exceeded — ...` | A `qdrant_search` call with reranking enabled sent a query/passage pair too large to fit in the Smart Embedder's GPU memory, even alone. This is deterministic — **retrying will not help**, and it is not about how many passages were sent. | Lower `QUERY_RERANK_MAX_CHARS` on the middleware to shorten passages, or lower the active Smart Embedder limit (`BGE_RERANK_MAX_LENGTH` for BASIC, `QWEN_RERANK_MAX_LENGTH` for ADVANCED). Do **not** retry and do not lower `rerank_top_k` — passage count is not the lever. |
| `Error: request body too large.` | Through this server: one `qdrant_ingest_file` or `qdrant_ingest_chunks` call carried more than `INGEST_MAX_CHUNKS` chunks (10000 by default), refused with 413 before anything was embedded. The middleware's own 25 MiB body limit maps to the same text but cannot be reached from MCP — the 4 MiB transport rejection below comes first. Unrelated to the rerank-capacity row above, which is never about request size. | Split the source across several calls sharing one `source_id`: point ids are deterministic, so the parts neither overlap nor duplicate. |
| `Request body too large` (bare text — no `Error:` prefix, no JSON-RPC envelope) | The streamable-HTTP transport rejected the request at its own 4 MiB cap, before this server's code or the middleware ever ran. This is the limit an MCP caller actually hits first on an oversized inline `qdrant_ingest_chunks` call. | Read `docs://workflows/ingest` for the size limits, then split the request across smaller calls or stage a file for `qdrant_ingest_file`. |
| `Error: rate limited by the middleware.` | Too many requests arrived too quickly. | Wait briefly, reduce concurrent calls, then retry. |
| `Error: a dependency is not ready (Qdrant or the embedder).` | Qdrant or the embedder (Smart Embedder, or the in-process model under `mini`) is not currently reachable from the middleware. | `qdrant_check_health` to see which dependency is down. Under `mini` its `Embedder detail` line says why; the three rows below cover it. |
| The row above, with `qdrant_check_health` showing `Embedder detail: loading` | `mini` only: the in-process model is still loading. Rarely seen: the middleware opens its port only after the model is loaded (about 15-20 seconds from a local SSD volume, longer on slow storage), so a client normally gets connection failures at a start, not this state. While it lasts, data routes answer the readiness gate's 503 `dependencies_unavailable`, and `/readyz` carries the reason in `embedder_detail`. | Wait, then call `qdrant_check_health` again; resend once `Ready` is yes. |
| The row above, with `Embedder detail: model not prepared: run the middleware-init-mini container`, or another load error | `mini` only: the model failed to load. Data routes answer the readiness gate's 503 `dependencies_unavailable`, with the reason in `/readyz` `embedder_detail`. Retrying will not help. | Report it to the operator: the one-shot `middleware-init-mini` container downloads the model, and the launcher (`up cpu mini`) runs it before the middleware. No tool fixes it. |
| The row above, with `Embedder detail: Qdrant <version> is older than 1.15.2: server-side BM25 is unavailable`, or `Qdrant version could not be read: server-side BM25 needs 1.15.2 or later` | `mini` only: Qdrant computes the BM25 sparse vector, which needs Qdrant 1.15.2 or later (the bundled image is v1.20.0). | Report it to the operator: upgrade Qdrant or switch to the bundled one. No tool fixes it. |
| `Error: the middleware did not respond (transient network failure)...` | A timeout or connection failure. A read — a GET, or a read-only POST: search, scroll, count, facet, retrieve, verify, reindex preflight — was already retried, up to `MCP_RETRY_ATTEMPTS` (3) attempts in all. A write is sent once and never retried, and may still have completed on the middleware. | Retry a read. For a write, check first (`qdrant_count_points` or `qdrant_read_points`); ingest and upsert are idempotent, so re-sending the same chunks is safe. If it keeps failing, `qdrant_check_health`. |
| `Error: the MCP server is not authorized against the middleware.` | This server's own bearer token is rejected by the middleware — a server configuration problem, not a request problem. | Report this rather than retrying; no client-side change fixes it. |
| `Error: the middleware failed with status 502 ...` mentioning `Smart Embedder server error 503` and `rerank_vram_pressure` | A `qdrant_search` rerank batch hit transient GPU memory pressure on the Smart Embedder. The middleware already retried it three times before giving up and wrapping it as a generic 502 — this is **not** a dependency outage, so `qdrant_check_health` will report everything healthy and send you looking in the wrong place. | Retry the call after a short wait, or lower `rerank_top_k` (fewer passages reach the reranker) or the middleware's `SMART_EMBEDDER_RERANK_BATCH_SIZE` (smaller sub-batches per call to the Smart Embedder). |
| `Error: collection too large to export — ...` | The whole-collection export exceeded its point or exact encoded-byte cap, possibly during the walk. No file was published. | Ask the operator to review the named cap and memory capacity; this tool has no filter parameter. |
| `Error: export capacity is occupied.` | All per-app export slots are in use. | Retry after the active export finishes. |
| `Error: inference admission budget exceeded.` | One request exceeds the conservative token or output estimate budget (413). | Reduce batch size, input length or requested vector output. |
| `Error: inference capacity remained occupied after retries.` | Native work holds the shared budget; upstream `request_budget_busy` 503 persisted through retries. | Retry after active work drains or reduce concurrent calls. |
| `Error: the middleware failed with status <N> ...` | Any other unmapped failure mode not covered by the rows above. | `qdrant_check_health` to check dependency status, then retry. |
| `Error: unexpected failure of type <Name>.` | An exception inside this server that is not a middleware response — a bug, not a request problem. | Retry once; if it repeats, report it with the tool name. |

## Refusals made by this MCP server itself (no HTTP call at all)

| What you see | What it means | What to call next |
|---|---|---|
| `Error: this operation destroys data: set confirm to the exact <noun> '<target>' to proceed` | A destructive tool (collection delete or recreate, point delete by id — or by filter with a mismatched `confirm`, since an omitted one runs the dry-run count instead — ingest with `replace_source=true`, payload replace via `qdrant_set_payload` with `mode="replace"`, payload clear, payload index delete, or reindex start) was called with a missing or mismatched `confirm`. | Resend with `confirm` set to the exact value named, once you are certain that value is correct. |
| `Error: replace is only supported for explicit ids: the middleware has no replace-by-filter endpoint...` | `qdrant_set_payload` was called with `selector="filter"` and `mode="replace"` — a full replace cannot be expressed as one filtered write across many differing payloads. | Use `mode="merge"` instead, or resolve the filter to explicit ids with `qdrant_scroll_points` and call again with `selector="ids"`. |
| `Error: recreate=true requires an explicit collection_name so that confirm can be checked against it` | `qdrant_create_collection` was called with `recreate=true` but no explicit `collection_name` — a defaulted name cannot be checked against a confirmation token. | Resend with `collection_name` set explicitly, plus a matching `confirm`. |
| `Error: at least one schema toggle must be provided` | `qdrant_update_schema_toggles` was called with every toggle omitted, so there is nothing to change. | Resend with at least one of `dense_on_disk`, `quantization`, `sparse_idf`, `sparse_on_disk`, or `on_disk_payload` set. |
| `Error: replace_source=true requires an explicit source_id (not the file-name default) so that confirm can be checked against it` | `qdrant_ingest_file` was called with `replace_source=true` but no explicit `source_id` — the file-name default cannot be safely confirmed against. | Resend with `source_id` set explicitly, plus a matching `confirm`. |
| `Error: points contains duplicate point_id values: <ids>` | `qdrant_upsert_points` was called with the same `point_id` more than once in one batch. | Remove or merge the duplicate entries and resend. |
| `Error: selector='ids' requires a non-empty ids list` | A tool that addresses points by id or filter (`qdrant_set_payload`, `qdrant_delete_payload_keys`, `qdrant_clear_payload`, `qdrant_delete_points`) was called with `selector="ids"` but an empty or missing `ids` list. | Resend with a non-empty `ids` list, or switch to `selector="filter"` with a `filters` object. |
| `Error: selector='filter' requires a non-empty filters object; an empty filter would match every point` | The same tools as above were called with `selector="filter"` but an empty or missing `filters` object, which would otherwise match every point. | Resend with a non-empty `filters` object, or switch to `selector="ids"` with an `ids` list. |
| `Error: mode='replace' requires an explicit collection_name so that confirm can be checked against it` | `qdrant_set_payload` was called with `mode="replace"` but no explicit `collection_name` — a defaulted name cannot be checked against a confirmation token. | Resend with `collection_name` set explicitly, plus a matching `confirm`. |
| `Error: payload keys cannot be blank` | `qdrant_delete_payload_keys` was called with a `keys` entry that is blank after whitespace is stripped. | Remove the blank entry and resend. |
| `Error: phrase_matching requires field_schema 'text'` | `qdrant_create_payload_index` was called with `phrase_matching=true` on an index whose `field_schema` is not `'text'`. | Either drop `phrase_matching`, or set `field_schema='text'` for that index. |
| `Error: duplicate payload index field: <field_name>` | `qdrant_create_payload_index` was called with the same `field_name` more than once in one call. | Remove or merge the duplicate entries and resend. |
| `Error: point ids cannot be blank` | `qdrant_delete_points` or one of the three payload writes received an `ids` entry that is empty or whitespace-only. | Remove the blank entry and resend. |
| `Error: selector='ids' writes one request per id and is capped at 1000 (<N> given)...` | A payload write (`qdrant_set_payload`, `qdrant_delete_payload_keys`, `qdrant_clear_payload`) named more than 1000 ids; each id costs its own request, so a larger set cannot finish or report inside one call. | Use `selector="filter"`, which writes any number of points in one request, or split the ids across several calls. |

One more refusal follows a read, never a write:
`Error: the count endpoint returned a response the count could not be
determined from; the delete must not proceed on an unverified count`. The
free dry-run count of `qdrant_delete_points` (`selector="filter"`, no
`confirm`) got a body with no readable count, and this server refuses to
report a guessed zero. Nothing was deleted; rerun the dry run, and call
`qdrant_check_health` if it repeats.

## Related tools

`qdrant_check_health`, `qdrant_list_collections`, `qdrant_get_reindex_status`,
`qdrant_verify_collection`.
