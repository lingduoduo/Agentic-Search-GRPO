# HTTP API reference

[← Back to README](../README.md)

This guide documents the local retrieval, web, chat/session, and health endpoints.

The retrieve → rank/rerank → grounded-inference composition is an internal implementation used by the chat and degraded branches of the endpoints documented here. Strong auto-search keeps its direct-first ranking, sufficiency gate, and provider fallback. These internals add no public endpoint and change no request or response schema. The offline `index_builder` populates the corpus before requests arrive; indexing is not performed by `/api/agent`.

## Retrieval server API

The retrieval server (`src/app/http/retrieval_server.py`, examples use `:8001`) exposes the retrieval core over HTTP. The demo server (`retrieval_demo.py`, TF-IDF) only serves `POST /retrieve`; the full server below adds per-mode and admin endpoints.

**Health:**
```bash
curl -s http://localhost:8001/health
# → {"status": "ok", "backend": "local"}
```

**Hybrid search with metadata filters** (`POST /search` — sparse+dense → RRF → MMR → optional rerank):
```bash
curl -s -X POST http://localhost:8001/search \
  -H "Content-Type: application/json" \
  -d '{"query": "what is FAISS?", "top_k": 5, "filters": {"source": "arxiv"}}'
# → {"results": [{"doc_id": "...", "title": "...", "text": "...", "score": 0.71, ...}],
#    "retrieval_mode": "hybrid", "executed_queries": ["what is FAISS?"], "latency_ms": 41.2}
```

**Per-mode retrieval** (`/internal/search/*`, admin-only — isolate one retrieval strategy, e.g. for evals):
```bash
# Sparse (BM25) only
curl -s -X POST http://localhost:8001/internal/search/sparse \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" -d '{"query": "vector database", "top_k": 5}'
# → retrieval_mode: "sparse"

# Dense (embeddings) only
curl -s -X POST http://localhost:8001/internal/search/dense \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" -d '{"query": "vector database", "top_k": 5}'
# → retrieval_mode: "dense"

# Hybrid with explicit fusion/MMR knobs
curl -s -X POST http://localhost:8001/internal/search/hybrid \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "vector database", "top_k": 5, "over_fetch": 4, "mmr_lambda": 0.5}'
# → retrieval_mode: "hybrid"

# Graph search: entity query expansion, not a knowledge graph. It scores
# below plain search on NFCorpus and SciFact (docs/benchmarks/graph-rag-entity-expansion.md).
# executed_queries lists the seed query plus each entity query that ran.
curl -s -X POST http://localhost:8001/internal/search/graph \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" -d '{"query": "who founded OpenAI", "top_k": 5}'
# → retrieval_mode: "graph"
```

**Demo server** (`retrieval_demo.py`, TF-IDF, no Java/embeddings — note `topk`):
```bash
curl -s -X POST http://localhost:8001/retrieve \
  -H "Content-Type: application/json" -d '{"query": "what is FAISS?", "topk": 5}'
```

**Standalone reranker** (`retrieval_rerank.py` — batch interface: `queries` + per-query `documents` lists):
```bash
curl -s -X POST http://localhost:8001/rerank \
  -H "Content-Type: application/json" \
  -d '{"queries": ["what is FAISS?"],
       "documents": [[{"title": "FAISS", "content": "FAISS is a similarity search library"},
                      {"title": "Cats", "content": "Cats are mammals"}]],
       "rerank_topk": 2}'
```

**Inspect / hot-reload retrieval config** (admin):
```bash
curl -s http://localhost:8001/api/admin/retrieval/stats \
  -H "Authorization: Bearer $ADMIN_TOKEN"
curl -s -X PATCH http://localhost:8001/api/admin/retrieval/config \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -d '{"result_cache_ttl": 600}'
# → {"applied": ["result_cache_ttl"]}
```
Admin-only (401/403 otherwise), as are the `/internal/search/*` and
`/internal/optimize/*` routes on this server. RRF `k` and MMR `λ` are fixed when
the service is built; unknown fields are rejected with 422.

## Web backend API

The FastAPI web backend (`src/internal/servers/web/app.py`, `:7860`) drives the UI and agent loops.

**Run the intent-routed agent** (`POST /api/agent`) — auto-routes search / chat / tool; `response.intent` reflects the chosen path:
```bash
curl -s -X POST http://localhost:7860/api/agent \
  -H "Content-Type: application/json" \
  -d '{"query": "Compare dense and sparse retrieval", "mode": "chat_loop", "top_k": 5}'
# → {"answer": "...", "intent": "chat", "citations": ["[D1]"], "documents": [...], "session_id": "..."}
```

`response.intent` is `"search" | "chat" | "tool" | "clarify"` and is the single field that drives the [intent-adaptive layout](frontend.md#ui-features) (`App.tsx` maps it to a `.results-layout` class). When the auto-router has no signal at all, it returns `intent="clarify"` instead of guessing; no agent runs, and the response carries a `clarification` object — `{"question": "...", "options": [{"route": "chat", "label": "..."}, ...]}` — for the caller to present. Resend the same query with the request field `route` set to `chat`, `search`, or `tool` to skip the router and dispatch through the normal auto path (any other value returns `422`). Read just the intent field:
```bash
curl -s -X POST http://localhost:7860/api/agent \
  -H "Content-Type: application/json" \
  -d '{"query": "find the onboarding checklist", "top_k": 5}' \
  | python -c "import sys, json; print(json.load(sys.stdin)['intent'])"
# → search
```

**Stream the same over SSE** (`POST /api/agent/stream`) — emits one `progress` event after each agent turn (via the `on_turn` callback), a `claim` event for each claim as it is verified, then `answer`, then `done` (which carries `request_id`, `session_id`, `citations`, `documents`, `intent`, `clarification`, `route`, `route_degraded`, `tool_calls`, and `control_flow_trace`; the frontend feeds `intent` to `setIntent`). The non-streaming `/api/agent` is unchanged:
```bash
curl -sN -X POST http://localhost:7860/api/agent/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Compare dense and sparse retrieval", "top_k": 5}'
# Server-Sent Events (one JSON object per `data:` line):
# data: {"type": "progress", "turn": 1, "text": "search · 5 docs"}
# data: {"type": "progress", "turn": 2, "text": "writing answer…"}
# data: {"type": "claim",    "text": "Dense retrieval embeds the query into a vector space."}
# data: {"type": "answer",   "text": "Dense retrieval embeds the query …"}
# data: {"type": "done",     "request_id": "...", "session_id": "...", "intent": "chat", "route": "chat", "citations": ["[D1]"], "documents": [...], ...}
```
On failure the stream yields `data: {"type": "error", "detail": "..."}` instead of `done`, which `streamAgent` surfaces as the error banner.

The grounded (Assist) path emits **`claim`** rather than streaming raw tokens,
because its answer *is* the join of the claims it has verified — there is nothing
to stream until a claim passes verification. A Dev Console client additionally
receives `trace` events. For a signed-in caller, an approval-gated tool produces
`approval_required` (`{"approval": {id, tool_name, arguments, expires_at}}`), and
a tool failure the tool loop cannot retry or degrade past produces `escalation_required`
(`{"escalation": {id, tool_name, arguments, category, message, attempts,
expires_at}}`). Answer them with `POST /api/agent/approvals/{id}` (`{"decision":
"approve" | "deny"}`) or `POST /api/agent/escalations/{id}` (`{"decision":
"retry" | "skip" | "cancel"}`); both return `403`/`404`/`409`/`410` for a
foreign, unknown, already-decided or expired id.

A stream that stays silent for `AGENTIC_SEARCH_SSE_HEARTBEAT_SECONDS` (default
15, `0` disables) receives a `: keepalive` comment frame, which SSE readers
ignore. All three SSE endpoints (`/api/agent/stream`, `/chat/send-chat-message`,
`/tool/send-tool-message`) send `Cache-Control: no-cache` and
`X-Accel-Buffering: no`, so a buffering proxy passes events through as they
arrive.

**`claim` and `trace` are best-effort; `answer` and `done` are the contract.** The
SSE queue is bounded and drops these two rather than blocking a slow consumer. No
data is lost when it does — the terminal `answer` event still carries the full
text — so a client must not assume it has seen every `claim`.

**WebSocket control channel** (`WS /api/agent/ws`) — the same run, the same
events and the same approval/escalation brokers as `/api/agent/stream`, with
decisions and cancellation sent over the socket instead of separate POSTs.
Signed-in callers only. Mint a single-use token first:
```bash
curl -s -X POST http://localhost:7860/api/agent/ws-token -H "Authorization: Bearer $TOKEN"
# → {"token": "...", "expires_in": 60}
```
`401` when not signed in, `429` past 10 tokens per user per minute, `503` when
Redis (which holds the tokens) is unreachable. Connect to
`/api/agent/ws?token=<token>` within 60 s; the token is consumed on first use,
and a missing, replayed or expired token — or one whose user is gone or
inactive — closes the socket with code `1008`.

Client events (JSON frames with a `type`):

| `type` | Payload |
|---|---|
| `session.start` | `{"request": {...}}` — an `/api/agent` request body |
| `approval.submit` | `approval_id`, `decision` |
| `escalation.submit` | `escalation_id`, `decision` |
| `session.cancel` | — |
| `ping` | — (answered with `pong`) |

The server sends `session.started` (`run_id`), then the stream's `progress`,
`claim`, `trace`, `approval_required`, `escalation_required`, `answer` and
`done` / `error` events, each with `run_id` added. One run at a time per
socket: a second `session.start` gets an `error` with `code: 409`. Malformed or
unknown events, and failed decisions, get an `error` event with an HTTP-style
`code` (`400`/`403`/`404`/`409`/`410`) and never close the socket.
`session.cancel` stops the run and answers `{"type": "done", "run_id": ...,
"cancelled": true}`; disconnecting also cancels it.

**Sessions:**
```bash
curl -s -X POST http://localhost:7860/api/sessions \
  -H "Content-Type: application/json" -d '{"title": "Search session"}'
curl -s http://localhost:7860/api/sessions/{session_id}
```

**A session can only be read or continued by the caller who owns it.** Reading
`/api/sessions/{id}`, continuing an existing session through `/api/agent`, and the
`/chat/*` session endpoints all gate on `caller_may_use_session`
(`src/internal/middleware/auth_middleware.py`).

**A caller who does not own the session gets `404`, not `403`** — deliberately. A
`403` would confirm the id exists, which is the one bit an id-guessing caller does
not already have. Do not treat `404` from these routes as proof the session was
deleted; it also means "not yours".

**Submit retrieval feedback** (`POST /api/feedback` — drives the feedback-GRPO training signal):
```bash
curl -s -X POST http://localhost:7860/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"session_id": "sess-123", "signal": "thumbs_down", "target": "retrieval"}'
# → {"ok": true}
```

`session_id` must name a session that exists and that the caller may use
(an anonymous session's id is its capability, as for every other session
route); anything else is `404` and nothing is written. The rows feed the SFT
and feedback-GRPO loaders, so the endpoint never accepts feedback for a
session it does not know. `target` is `retrieval` (the sources were wrong),
`generation` (the answer was wrong given the sources) or `overall` (default). The answer panel's thumbs bar
posts it; `GET /api/admin/evals/summary` and the training loader read it back
apart (`by_target`, `metadata["human_signal_target"]`).

**Process telemetry** (`GET /api/admin/metrics`, admin only): the per-route
latency window, the same recent `/api/agent` requests split into their
retrieval share (ms, docs, cache-hit rate), their generation share (answer
synthesis only: ms, prompt/completion tokens) and their auxiliary LLM calls
(query transforms, sufficiency checks, intent recognition — kept apart so
they cannot inflate "generation"), the feedback summary by target, and the
state of each circuit breaker the process has used so far (`circuits`:
SerpAPI, browser search, the HTTP reranker, remote LLM servers).
Recorded in every web process; this is the production-reachable read of it.
Each assistant turn also carries its own split as `metadata.stage_metrics`.
Only `/api/agent` opens the scope; the `/search`, `/chat` and `/tool` direct
surfaces and the `web_search` tool (which does not go through
`SearchClient`) are not counted, and the LiteLLM backend is not hooked.

### Request paths & dispatch

Both `POST /api/agent` and `/api/agent/stream` run the same dispatcher
(`_run_agent_impl`). The optional `mode` field selects the path; **when `mode` is
omitted (the default, and what the bundled UI always sends) the request goes
through the auto-router, which may also ask the user to clarify.** Every path
returns the same shape `(answer, citations, documents, intent, …)` with
`intent ∈ {search, chat, tool, clarify}`; `clarify` is reachable only through
the auto-router and carries no agent output.

All three multi-turn paths are **conversation-aware** — `search_agent`,
`tool_agent`, and `chat_loop` thread bounded prior session turns into the loop.
Search mode uses the tighter `SEARCH_AGENT_HISTORY_MESSAGES` limit because it
also carries long retrieval observations. The prior turns loaded for a request
are the newest messages that fit `AGENTIC_SEARCH_MEMORY_HISTORY_TOKENS` (default
2500 estimated tokens, never more than 40 messages); on `/api/agent` the turns
that fall outside it are summarized by default (`AGENTIC_SEARCH_MEMORY_COMPRESSION`
unset means on here; any value other than `1`/`true`/`yes`, such as `0`, turns
it off).

For the shared search pipeline, prior session messages are bounded and used to resolve follow-up retrieval queries while the original user query remains the inference question. Candidate retrieval then preserves access filters, ranking deduplicates and optionally reranks/diversifies the candidates, and inference runs only with ranked evidence. Empty evidence produces a deterministic no-results response; a retrieval outage produces a deterministic unavailable-sources response. Finalization persists the answer, citations, documents, and normalized `pipeline_stages` metadata for both JSON and SSE delivery.

| `mode` | Path / loop | `intent` | Requires |
|---|---|---|---|
| _(omitted)_ | auto-router → chat/search/tool strategy; search is direct-first | varies | configured services |
| `search_agent` | `SearchAgentLoop` (multi-turn search) | `search` | local model (else `400`) |
| `tool_agent` | `ToolAgentLoop` (OpenAPI/MCP tools) | `tool`/`search`/`chat` | local model (else `400`) |
| `chat_loop` | `AgenticRAGLoop` (decompose + HyDE) | `chat` | LLM client |
| `hybrid_search` | internal + web fan-out, MMR-merged | `search` | — |
| `search_tool` | raw retrieval, no synthesis | `search` | — |

A model that fails during the request — the LLM provider unreachable or
answering 5xx/429, or the inference server down or behind an open circuit — does
not fail it with `502`: the dispatcher answers search-only instead, with
`hook_metadata.route_degraded="model_unavailable"`. An explicit `mode` degrades
against the internal corpus only; auto mode keeps the request's
`source_provider`. The `400` above is for a local model that is not configured
at all.

**Auto-router:** a non-`auto` source forces `search`; otherwise deterministic
regex cues, an optional learned intent model, an optional LLM classifier, and a
rule-based heuristic choose `chat`, `search`, or `tool` whenever any of them has
a signal. Bare terms such as `RAG` and `GRPO` are deterministic searches. When
none of those steps has a signal at all, the router returns `intent="clarify"`
and asks the user instead of guessing (see [Auto-router decision order](request-routing.md#auto-router-decision-order)).

For an unfiltered auto-routed search, `source_provider=auto` means **internal
retrieval → sufficiency gate → SerpAPI → configured browser-search service**.
The first provider with sufficient evidence wins. If none returns evidence, the
response keeps `intent="search"`, has empty citations/documents, and reports
`No results found for: <query>` or that every source is unreachable. It does not
substitute a local-model answer. Signing in does not change this sequence — it
narrows what each provider may return. See
[Access control](request-routing.md#access-control).

`hook_metadata` carries `mode`, `route`, optional `route_degraded`, and search
details such as `search_mode`, `external_provider`, `tier`, and `top_score`.
The complete field-level contract, explicit-source behavior, and worked examples
are in [API request routing](request-routing.md).

The request's optional `domain` (default `web`) adds a search-source hint to web
provider queries; `GET /api/search-domains` lists the 20 accepted categories with
their `description`, `typical_sources`, `source_sites`, `tools` (seeded public-data tool names) and `category` (the family
the UI groups them under; empty for `web`), plus the ordered `categories`
families as `{"category", "name"}`. Legacy topic identifiers are accepted
as aliases. Instead of `domain`, `domains` takes up to three categories searched
in parallel and fused (RRF), and returns 400 when sent with a `domain` other than `web`; the response and the streaming `done` event echo
`domains` (null for a single category). `domains: ["auto"]` (opt-in) lets the
server pick the categories; then `domains` echoes the picks, even a single one,
and `auto_domains` reports `{"selected": [...], "status": "ok" | "unavailable"}`
(null otherwise) on the response and the `done` event. Mixing `auto` with named
categories, or `domain: "auto"`, returns 400, as does `auto` with an explicit
mode other than `search_tool` or `hybrid_search` (rejected up front, whatever it
would have picked). See
[Automatic category selection](search-engine.md#automatic-category-selection),
[Multi-category search](search-engine.md#multi-category-search) and
[Domains over HTTP](search-engine.md#domains-over-http-and-in-the-web-ui).

## Chat and session API

Chat session management and search-flow routing live on the web backend (`:7860`) under the `/chat`, `/search`, and `/query` routers (`src/internal/handler/{chat,search,query}_handler.py`). The streamed send-message flow itself is `POST /api/agent` / `/api/agent/stream` above; these endpoints manage the sessions and feedback around it.

**Chat sessions** (`/chat`):
```bash
# Create a session
curl -s -X POST http://localhost:7860/chat/create-chat-session \
  -H "Content-Type: application/json" -d '{"title": "Onboarding questions"}'
# → {"chat_session_id": "..."}

# List the user's sessions / fetch one with its messages
curl -s http://localhost:7860/chat/get-user-chat-sessions
curl -s http://localhost:7860/chat/get-chat-session/{session_id}

# Rename / delete
curl -s -X PUT http://localhost:7860/chat/rename-chat-session \
  -H "Content-Type: application/json" \
  -d '{"chat_session_id": "...", "name": "Renamed"}'
curl -s -X DELETE http://localhost:7860/chat/delete-chat-session/{session_id}
```

**Per-message feedback** (`POST /chat/create-chat-message-feedback`):
```bash
curl -s -X POST http://localhost:7860/chat/create-chat-message-feedback \
  -H "Content-Type: application/json" \
  -d '{"chat_message_id": "...", "is_positive": true, "feedback_text": "spot on"}'
```

**Search-flow classification** (`POST /search/search-flow-classification` — keyword-search vs chat routing):
```bash
curl -s -X POST http://localhost:7860/search/search-flow-classification \
  -H "Content-Type: application/json" -d '{"user_query": "find the Q3 onboarding deck"}'
# → {"is_search_flow": true}
```

**Direct search message** (`POST /search/send-search-message` — optional query expansion, streamable):
```bash
curl -s -X POST http://localhost:7860/search/send-search-message \
  -H "Content-Type: application/json" \
  -d '{"search_query": "vector database benchmarks", "run_query_expansion": true, "num_hits": 10, "stream": false}'
```

**Search history** (`GET /search/search-history`):
```bash
curl -s http://localhost:7860/search/search-history
```

`GET /query/standard-answer` exists but is an Enterprise-gated stub — it returns `501` ("Standard Answers is an Enterprise feature … not available in this deployment") in the open-source build.

## Memory API

Per-user long-term memory on the web backend (`:7860`), under `/api/memory`
(`src/internal/core/memory/router.py`). The caller's bucket is their signed-in user;
an anonymous caller shares the `default_user` bucket, or gets `401` when
`AGENTIC_SEARCH_MEMORY_REQUIRE_AUTH` is on. Every memory belongs to one of six
categories, in this fixed order: `constraints`, `preferences`, `profile`,
`projects`, `decisions`, `general`. An unknown category name is treated as
`general`.

**Save** (`POST /api/memory/save`). `category` is optional. Omitted, the text is
classified by keyword (for example "allergic" files it under `constraints`):
```bash
curl -s -X POST http://localhost:7860/api/memory/save \
  -H "Content-Type: application/json" \
  -d '{"text": "Moved to Munich", "category": "profile"}'
# → {"memory_id": "mem_..."}
```

**List** (`GET /api/memory/list`). Each item carries its `category`, and the
optional `?category=` filter returns one category:
```bash
curl -s "http://localhost:7860/api/memory/list?category=profile"
# → {"memories": [{"id": "mem_...", "text": "Moved to Munich", "category": "profile", "updated_at": "..."}]}
```

**Search** (`POST /api/memory/search`). The optional `category` restricts the
hits to that category. Scoring uses the app's memory encoder when
`AGENTIC_SEARCH_MEMORY_SEMANTIC` loaded one, and BM25 alone otherwise:
```bash
curl -s -X POST http://localhost:7860/api/memory/search \
  -H "Content-Type: application/json" \
  -d '{"query": "where does the user live", "max_results": 5, "category": "profile"}'
# → {"results": [{"id": "mem_...", "text": "Moved to Munich", "score": 0.83}]}
```

**Index** (`GET /api/memory/index`) returns the caller's memory hierarchy. The
root holds the overall summary and the total count. Categories come in the fixed
order above, and empty ones are omitted. A summary is whatever the last
consolidation or summary refresh stored, so it can lag a write that came after
it. A category that was never summarized has `""`. With no stored root summary,
the root shows the category-count line:
```bash
curl -s http://localhost:7860/api/memory/index
# → {"root": {"summary": "constraints 1 · preferences 1", "memory_count": 2},
#    "categories": [
#      {"name": "constraints", "summary": "1 memories; key terms: allergic, peanuts; latest: I'm allergic to peanuts",
#       "memory_count": 1, "memories": [{"id": "mem_...", "text": "I'm allergic to peanuts", "updated_at": "..."}]},
#      {"name": "preferences", "summary": "", "memory_count": 1, "memories": [...]}]}
```

**Consolidate** (`POST /api/memory/consolidate`). The request is unchanged
(`resolve_conflicts`, default `true`). It uses the backend's LLM and memory
encoder when they are configured, and deterministic rules when they are not. The
steps run in this order:

1. Exact duplicates within a category collapse to the newest copy. The match
   ignores case and whitespace.
2. Near-duplicates within a category are merged. The test is token Jaccard
   ≥ 0.6, and with an encoder the cosine must also be ≥ 0.9. With an LLM the
   newest copy is rewritten as one merged sentence. Without one, the newest copy
   is kept.
3. Contradictions are resolved when `resolve_conflicts` is true. With an LLM,
   each category (its newest 30 memories) is checked for memories that a newer
   one makes obsolete. Without an LLM, the newest memory wins among those that
   share `metadata.tags[0]`. A superseded row is soft-deleted and records
   `metadata.superseded_by`.
4. With an LLM, `general` memories are reassigned to a better-fitting
   category.
5. Dirty category summaries and the root summary are rebuilt. With an LLM,
   each category gets one short sentence. Without one, the summary is
   deterministic: the count, the top 5 key terms, and the 2 newest memories.
   The root is always the category-count line.

`constraints` memories are protected. Steps 2 to 4 never delete, merge, supersede
or move one, so only an exact duplicate of a constraint is removed. LLM replies
are untrusted: only ids from the batch that was sent are honored, and an
unparseable reply changes nothing. The report:
```bash
curl -s -X POST http://localhost:7860/api/memory/consolidate \
  -H "Content-Type: application/json" -d '{"resolve_conflicts": true}'
# → {"report": {"initial": 12, "duplicates_removed": 1, "merged": 2,
#     "conflicts_resolved": [{"category": "profile", "kept": "Moved to Munich", "superseded": ["Lives in Berlin"]}],
#     "reclassified": 1, "summaries_rebuilt": 4, "final": 8}}
```
A `conflicts_resolved` entry carries `category` when an LLM made the call, and
`attribute` (the shared tag) when the tag rule did.

Consolidation also runs on its own after a signed-in turn. It runs in the
background, once the user's active memory count has grown by
`AGENTIC_SEARCH_MEMORY_CONSOLIDATE_EVERY` (default `10`) since the last
consolidation. On other turns, only the dirty summaries are refreshed. A user
with no consolidation marker yet (for example, right after upgrading) gets the
marker seeded at their current count on the first turn, with no consolidation.
The automatic path uses the LLM client only when
`AGENTIC_SEARCH_MEMORY_AUTO_CURATE` is on; otherwise it runs deterministically
(no LLM merge or supersede). Manual `POST /api/memory/consolidate` always uses
the LLM client when one is configured. The automatic path shares a per-user guard with per-turn capture, so the two never
interleave: each waits up to 30 seconds for the other, then skips that turn and
logs a warning. Manual `POST /api/memory/consolidate` does not take the guard,
so it can overlap a background capture or consolidation for the same user.

`GET /api/memory/profile`, `POST /api/memory/profile/generate` and
`POST /api/memory/curate` are unchanged. The last two return `503` without an
LLM.

## API health checks

Web backend: `http://localhost:7860` · Retrieval server: `http://localhost:8001`

**Generate a dev JWT** (required for admin endpoints):

```bash
export TOKEN=$(bin/gen_dev_token.sh)   # or: source bin/gen_dev_token.sh
```

**Core**

```bash
curl -s http://localhost:7860/health                  # web server (liveness, always ok)
curl -s http://localhost:7860/ready                   # 200 ready / 503 not_ready: store + retrieval checks
curl -s http://localhost:7860/metrics                 # Prometheus; only with AGENTIC_SEARCH_METRICS_ENABLED=1, else 404
curl -s http://localhost:8001/health                  # retrieval server
curl -s http://localhost:7860/settings                # tier / license status (no auth)
```

**Search & chat**

```bash
curl -s -X POST http://localhost:7860/api/agent \
  -H "Content-Type: application/json" \
  -d '{"query": "What is FAISS?", "mode": "search_tool"}'

curl -s http://localhost:7860/api/sessions/SESSION_ID -H "Authorization: Bearer $TOKEN"

curl -s -X POST http://localhost:8001/retrieve \
  -H "Content-Type: application/json" -d '{"query": "dense retrieval", "topk": 3}'
```

**Admin — analytics, billing, reporting**

```bash
curl -s "http://localhost:7860/analytics/query?start=2024-01-01&end=2025-12-31" \
  -H "Authorization: Bearer $TOKEN"
curl -s http://localhost:7860/admin/billing/billing-information -H "Authorization: Bearer $TOKEN"
curl -s http://localhost:7860/admin/usage-report                -H "Authorization: Bearer $TOKEN"
```

**Admin — hooks, rate limits, web search**

```bash
curl -s http://localhost:7860/admin/hooks/specs              -H "Authorization: Bearer $TOKEN"
curl -s http://localhost:7860/admin/hooks                    -H "Authorization: Bearer $TOKEN"
curl -s http://localhost:7860/admin/token-rate-limits/users  -H "Authorization: Bearer $TOKEN"
curl -s http://localhost:7860/admin/web-search/search-providers -H "Authorization: Bearer $TOKEN"
```

**Admin — license**

```bash
curl -s http://localhost:7860/license       -H "Authorization: Bearer $TOKEN"
curl -s http://localhost:7860/license/seats -H "Authorization: Bearer $TOKEN"
```

**SCIM** (uses SCIM bearer token, not a JWT)

```bash
curl -s http://localhost:7860/scim/v2/ServiceProviderConfig  # no auth
curl -s http://localhost:7860/scim/v2/Users  -H "Authorization: Bearer $SCIM_TOKEN"
curl -s http://localhost:7860/scim/v2/Groups -H "Authorization: Bearer $SCIM_TOKEN"
```
