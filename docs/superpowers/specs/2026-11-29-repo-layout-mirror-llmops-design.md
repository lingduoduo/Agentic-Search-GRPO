# Repo layout: mirror LLMOps-Flask-Service

**Status:** design, awaiting approval · **Date:** 2026-11-29 · reviewed by a
builder check; open questions answered by the owner

## Intent

Reorganize `src/` to the layer-by-role layout of the owner's
[LLMOps-Flask-Service](https://github.com/lingduoduo/LLMOps-Flask-Service)
repo. Three problems motivate it, in the owner's words:

1. **Hard to find things.** `src/internal` is 387 files organized partly by
   feature (`servers/scim/`, `servers/billing/`) and partly by subsystem, so a
   newcomer cannot predict where something lives.
2. **Hard to explain to someone new.** There is no one-line rule for what goes
   where.
3. **Lots of duplicated structure.** The same concept lives in several
   same-named places:
   - retrieval in 3 places: `context/retrieval`, `internal/retrieval`, `servers/retrieval`;
   - "search" in 5 places;
   - tools in 3 places: `internal/tools`, `servers/tools`, `mcp_server/tools`;
   - two config roots: `internal/configs`, `shared_configs`;
   - 21 files named `models.py` and 20 named `api.py`.

The reference layout fixes all three with one rule: **a folder is a role**.

## Goals

- Every module under `src/` lives in the folder for its role. The folder rule
  below is the whole explanation a newcomer needs.
- Mixed modules are **split by role**. 30 server files hold HTTP routes plus
  logic and/or schemas; the largest is `servers/web/app.py` at 3,650 lines.
- File names say what they are (`scim_handler.py`, not `api.py`).
- Enterprise features (SCIM, billing, tenants, license, user groups, token
  rate limits, query history, reporting, analytics, enterprise settings) are
  **kept and moved** like everything else.
- Delivered in **one PR**, built as a sequence of commits that each pass the
  full suite. This was chosen over a phased rollout.

## Non-goals

- Deleting dead code. About 169 modules are not loaded at server start; most
  are offline training/indexing. Leave them all in place, just moved.
- Merging duplicated *logic*, e.g. the two live search pipelines
  `context/pipeline.py` and `internal/search/pipeline.py`. They are moved side
  by side so the duplication is visible. Merging them changes behaviour and is
  a follow-up.
- Changing HTTP routes, request/response shapes, DB schema, env var names, or
  the frontend (separate repo).
- Python packaging changes beyond what the move needs.

## Anti-goals (a failure even if everything "works")

- Any behaviour change: a route, response, log message, metric name, or
  default that differs after the move. **Logger names are the one accepted
  exception** *(owner's decision)*. The 138 modules using
  `getLogger(__name__)` take their new module path. The 5 tests that assert on
  logger names are updated, and the PR notes the change for anyone filtering
  logs by logger.
- `docker compose` or the documented run commands broken or silently pointing
  at old paths.
- Compatibility shim modules left at old paths. Every importer is updated
  instead.

## Constraints

- FastAPI, not Flask: the reference's `handler`/`router` split maps onto
  FastAPI `APIRouter`s registered in one place.
- Imports keep the `src.` prefix (`src.internal.handler...`). Bare top-level
  names like `config` would clash with PyPI packages and break the
  `PYTHONPATH=src:.` convention. *Owner did not object.*
- Use `git mv` for every whole-file move, so history and blame follow the file.
  Split files lose blame on the moved halves; that is accepted.
- CI (`Python Unit Tests`, lint, Docker image, compose stack, eval gates) must
  pass. Torch-free CI skips torch tests, so the full suite must also be run
  locally with torch installed.
- Path references outside `src/` must move in the same PR:
  - `docker/`, `Dockerfile` and `deploy/`, which start services by module path
    (`src.internal.servers.web.app:app`, `...retrieval.demo`,
    `...web_search.serp`, `src.internal.mcp_server.api`);
  - `pyproject.toml`;
  - `.github/workflows/`: `ci.yml` imports the web app inside the Docker image,
    and `eval-gate.yml` runs `src.internal.retrieval.*` and
    `src.model.pre_training.*.cli` by module path;
  - `README.md` and `.claude/CLAUDE.md`, which carry every run command;
  - `docs/` (excluding `docs/superpowers/archive/`, which is historical);
  - `examples/`;
  - `tests/`: **imports only** *(owner's decision)*. Test files stay where
    they are, and re-laying `tests/` to mirror the new tree is a follow-up.
    This keeps the before/after test comparison one-to-one.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Exact mirror in one go; split mixed files by role | Most consistent result; real refactoring, a large review, and each feature spread across handler/service/schema |
| B | Mirror the layout, move whole files, in phases | Lower risk and reviewable; some files stay mixed until later |
| C | Keep feature folders, standardize the files inside each | Features stay together; not the reference layout, and doesn't fix cross-feature duplication |

The owner picked **A**.

## Target layout and the folder rule

```
src/
  app/http/          process entry points: build the app, mount routers, run uvicorn
  config/            all configuration (merged internal/configs + shared_configs)
  internal/
    handler/         HTTP/MCP endpoints only: parse request, call a service, shape response
    service/         business logic called by handlers
    schema/          Pydantic request/response models
    entity/          enums, constants, plain domain dataclasses and records shared across layers
    router/          one place that registers every handler on each app
    middleware/      ASGI/FastAPI middleware
    extension/       wiring to external systems: database, redis, cache, logging, metrics
    exception/       exception types + error handlers
    task/            background tasks and lifecycle jobs
    core/            the AI engine, no HTTP
      agent/  rag/  retrievers/  indexing/  tools/  memory/  language_model/  prompts/  routing/  chat/
  pkg/               generic helpers with no project knowledge (paginator, resilience, utils)
  training/          offline pre/post-training (no reference counterpart)
```

**Naming:**
- handler, service, schema, entity and extension files are named
  `<topic>_<role>.py` (`scim_handler.py`, `scim_service.py`, `scim_schema.py`);
- `core/` keeps descriptive module names (`core/retrievers/hybrid.py`).

**Folders beyond the reference:** `core/` gets subfolders the reference lacks,
because this project has subsystems it doesn't:
- `rag/` (retrieve → prompt → answer pipelines);
- `indexing/` (offline index build);
- `prompts/`, `routing/` and `chat/` (the chat loop engine);
- `training/` sits outside the service.

There is **no `internal/model/`** *(owner's decision)*. The reference uses it
for SQLAlchemy tables, and this repo has none: `db/models.py` is plain
`@dataclass` records. Those records go to `entity/`, and `model/` is added only
when real tables exist. Everything else uses the reference's folder names
unchanged.

## Mapping (package level)

| Current | Target |
|---|---|
| `servers/web/app.py` (3,650 lines) | `app/http/web_app.py` (app factory + lifespan); route functions → `internal/handler/*_handler.py` by topic; logic → `internal/service/`; Pydantic models → `internal/schema/`; the `include_router` list → `internal/router/web_router.py` |
| other `servers/web/*` | handlers / services by role (`ws_channel` → handler; `run_driver`, `seeding`, `datasets` logic → service; `readiness` → handler) |
| `servers/retrieval/{demo,hybrid,server,rerank}.py` | entry + argparse + `uvicorn.run` → `app/http/retrieval_*.py`; routes → `internal/handler/retrieval_handler.py` etc.; `eval_router.py` → handler; corpus loading → service |
| `servers/web_search/{serp,google,browser}.py` | entries → `app/http/web_search_*.py`; provider logic → `core/retrievers/web_search/` |
| `mcp_server/api.py`, `mcp_server/tools/*` | `app/http/mcp_app.py`; tool registrations → `internal/handler/mcp_*_handler.py`; logic → service |
| `servers/<feature>/api.py` (SCIM, billing, tenants, license, users, user_group, oauth, features, query_history, reporting, analytics, enterprise_settings, token_rate_limits, limits, settings, manage, evals, tools, admin_surface, query_and_chat, secondary_llm_flows) | `internal/handler/<feature>_handler.py` |
| `servers/<feature>/models.py` (Pydantic) | `internal/schema/<feature>_schema.py` |
| `servers/<feature>/{service,dal,filtering,…}.py` | `internal/service/<feature>_service.py` (several per feature when large) |
| `servers/middleware/` | `internal/middleware/` |
| `servers/error_handling/` | `internal/exception/` |
| `servers/redis/` | `internal/extension/redis_extension.py` + services |
| `internal/db/engine/` | `internal/extension/database_extension.py` (+ engine helpers alongside) |
| `internal/db/models.py` (298 lines, dataclass records, no ORM) | `internal/entity/<topic>_entity.py` |
| other non-Pydantic `models.py` (`context/models.py`, `search/models.py`, …) | stay with their package under `core/`, renamed to say what they hold; Pydantic ones → `internal/schema/` when used by handlers |
| `internal/db/{store,dal,memory,utils}.py` | `internal/service/` (data access is service-level in the reference) |
| `internal/db/{enums,constants}.py`, `shared_configs/enums.py`, `connectors/models.py` | `internal/entity/` |
| `internal/configs/`, `shared_configs/` (non-enum) | `config/` |
| `internal/cache/`, `internal/observability/`, `internal/file_store/` | `internal/extension/` |
| `internal/auth/`, `access/`, `feature_flags/`, `hooks/`, `feedback/` | `internal/service/` (auth checks used as dependencies stay callable from handlers) |
| `src/agents/` | `core/agent/` |
| `src/context/`, `internal/search/` | `core/rag/` (both pipelines side by side) |
| `internal/retrieval/` | `core/retrievers/` |
| `internal/document_index/` | `core/indexing/` |
| `internal/tools/` (incl. `public_data/`) | `core/tools/` |
| `internal/memory/` | `core/memory/` |
| `internal/llm/`, `model/serving.py` | `core/language_model/` |
| `internal/prompts/`, `internal/routing/`, `internal/chat/` | `core/prompts/`, `core/routing/`, `core/chat/` |
| `internal/utils/`, `internal/resilience/` | `pkg/` |
| `model/pre_training/`, `model/post_training/` | `training/pre_training/`, `training/post_training/` |

## How mixed files are split

- A handler keeps only route declarations, request parsing, auth
  dependencies, and response shaping. Everything else moves to a service
  function that the handler calls with the same arguments.
- Code is **moved, not rewritten**. Function bodies, names, signatures and
  behaviour stay identical; only module location and imports change. Where a
  route body is pure logic, the whole body moves into the service and the
  route becomes a one-line call.
- Closures inside `create_*_router(...)` factories that capture app state
  become explicit service parameters only where needed to move them. Otherwise
  the factory stays in the handler, and with it the qualified names of guard
  functions defined inside it.
- **Auth guards stay in the handler.** *Builder's call, made to keep the
  security check intact.* `servers/web/auth_check.py` refuses to start the app
  when a route is neither public nor visibly guarded. "Visibly guarded" means
  an allowlisted dependency, or a direct call to an allowlisted guard in the
  route body itself; the check reads the source to find those calls. 21 route
  bodies guard themselves inline. When such a route is split, the guard call
  stays at the top of the handler and the rest of the body moves to the
  service. The check is not taught to follow calls into services, because that
  would weaken reviewed security code. Every allowlist entry (module path +
  qualified name) is updated to its new location, and the startup check
  passing is part of verification.

## Verification

- Full `pytest` locally with torch installed: same pass/skip counts as `main`
  apart from tests added by this PR.
- `ruff check` and `ruff format` are clean.
- A path guard: `git grep` for the old roots (`src.internal.servers`,
  `src.agents`, `src.context`, `src.shared_configs`, `src.model.`,
  `internal/servers/`, …) outside `docs/superpowers/archive/` must return
  nothing.
- Each entry point starts and serves `/health` or its equivalent: web app,
  the four retrieval servers, the web-search servers, the MCP app.
- The registered routes of the web app (method + path) are identical before
  and after. Dump them on `main`, dump them on the branch, diff.
- CI fully green, including the Docker image and compose-stack jobs.

## Left to the builder

- Topic boundaries when splitting `servers/web/app.py` into handlers, and how
  many service modules a large feature gets.
- How the dataclass records are grouped into `internal/entity/` files.
- Commit ordering, as long as every commit passes the suite.
- Whether a module goes to `pkg/` or `service/` when it is borderline. The test
  is whether it knows about this project's domain.
