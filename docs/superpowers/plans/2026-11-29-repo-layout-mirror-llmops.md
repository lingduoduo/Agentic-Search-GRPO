# Repo Layout Mirror Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize `src/` into the layer-by-role layout of LLMOps-Flask-Service
without changing behaviour, as one PR whose every commit passes the suite.

**Architecture:**
- Task 1 freezes observable behaviour into contract tests: routes, entry
  points, lazy exports, registered tools, and retired paths.
- Task 2 makes moves mechanical: absolute imports, plus a codemod that moves
  modules and rewrites every reference.
- Tasks 3–12 each retire a set of old paths. Each task adds those roots to the
  retired-path guard first (red), moves or splits the code (green), and
  commits.

**Tech Stack:** Python 3.12, FastAPI, pytest, ruff, git.

**Spec:** `docs/superpowers/specs/2026-11-29-repo-layout-mirror-llmops-design.md`
(its mapping table is the source of truth for where every package goes).

## Global Constraints

- Imports keep the `src.` prefix. No compatibility shims at old paths.
- `git mv` for every whole-file move.
- Code is moved, not rewritten: bodies, names, signatures and behaviour stay
  identical.
- Auth guard calls stay in the handler. Allowlist entries in the route auth
  check are updated, never loosened.
- Logger names change with module paths; that is the only accepted
  observable change.
- No `internal/model/`. Dataclass records go to `internal/entity/`.
- `tests/`: imports only. Test files are not moved.
- Every reference outside `src/` moves in the same task as its target:
  `docker/`, `Dockerfile`, `deploy/`, `.github/workflows/`, `pyproject.toml`,
  `README.md`, `.claude/CLAUDE.md`, `docs/` (not `docs/superpowers/archive/`),
  `examples/`, `tests/`.
- File naming: handler, service, schema, entity, extension and task files are
  named `<topic>_<role>.py`.
- Every commit passes `pytest` (with torch installed) and
  `ruff check . && ruff format --check .`.

## Review Focus

1. **Patch targets after a split.** A test that patches `handler_mod.name`
   while the service now looks up `service_mod.name` passes against the real
   code, a false green. Every `mock.patch` / `monkeypatch.setattr` target in a
   split task must name the module where the name is looked up after the
   split. Pinned by Task 2's codemod rewriting string targets, and by each
   split task's step "patch targets audited".
2. **Import-time registration.** MCP tool decorators and
   `tool_knowledge_base()` seed registries on import. A move that changes
   import order can drop tools silently. Pinned by Task 1's
   `test_registered_tools_match_snapshot`.
3. **Depth-relative paths.** `parents[N]` / `parent.parent.parent` break
   silently when nesting depth changes:
   - `retrieval/domain_eval.py:108`;
   - `utils/license.py:28`;
   - `model/pre_training/categories/cli.py:37`.

   Data files next to their module (`retrieval/acronyms.json`) must move with
   it. Pinned by Task 1's `test_module_relative_resources_exist`.
4. **Relative lazy-export strings.** `src/__init__.py`'s `_LAZY_EXPORTS` and
   the `__getattr__` maps in `document_index`, `observability`, `utils`,
   `grpo` and `ppo` use relative module strings that text search for old
   paths misses. Pinned by Task 1's `test_lazy_exports_resolve`.
5. **Startup auth check.** `check_router_auth` runs inside the web app factory
   and refuses to start on any guard it can't find. Pinned by Task 1's
   `test_entry_points_build`, which builds the web app.

---

### Task 1: Behaviour contract tests

**Files:**
- Create: `tests/regression/test_layout_contract.py`
- Create: `tests/fixtures/layout/web_routes.json`, `tests/fixtures/layout/registered_tools.json`
- Commit first: `docs/superpowers/specs/2026-11-29-repo-layout-mirror-llmops-design.md`, this plan

**Interfaces:**
- Produces, used by every later task:
  - `RETIRED_ROOTS: list[str]` at the top of `test_layout_contract.py`.
    Dotted roots such as `"src.internal.configs"`. Tasks append to it.
  - `ENTRY_POINTS: dict[str, tuple[str, str]]`, mapping a name to
    `(module, attribute)`. Tasks edit the module paths.
  - `RESOURCE_PATHS: list[tuple[str, str]]`, pairs of `(module, attribute)`
    whose value is a `Path` that must exist. Tasks edit the module paths.

- [ ] **Step 1: Branch and commit the design and this plan**

```bash
git checkout -b refactor/repo-layout-mirror
git add docs/superpowers/specs/2026-11-29-repo-layout-mirror-llmops-design.md docs/superpowers/plans/2026-11-29-repo-layout-mirror-llmops.md
git commit -m "docs: design and plan for repo layout mirror"
```

- [ ] **Step 2: Write the contract tests**

`test_web_routes_match_snapshot`
- Build the app with `create_web_app()`.
- Collect `sorted({(m, r.path) for r in app.routes for m in getattr(r, "methods", {"WS"})})`.
- Assert it equals `web_routes.json`.

`test_entry_points_build`
- For each `ENTRY_POINTS` value, import the module and get the attribute.
- Assert it is a `FastAPI` instance or a callable returning one. Call it when
  it's callable; the web factory runs `check_router_auth`.
- Initial entries:
  - `web`: `("src.internal.servers.web.app", "create_web_app")`;
  - the retrieval servers `demo`, `hybrid`, `server` and `rerank`, and the
    web-search servers `serp`, `google` and `browser`, each with its current
    module and the app/factory attribute it exposes (read each file to find
    it);
  - `mcp`: `("src.internal.mcp_server.api", <app attr>)`.

`test_no_retired_paths`
- For each root in `RETIRED_ROOTS`, run
  `git grep -nwF <root>`, plus `git grep -nF <root with dots as slashes>`.
- Scope: all tracked files except `docs/superpowers/` and this test file.
  Specs, plans and archives are historical records and must keep the old
  paths; this plan's own mapping depends on them.
- Assert no output.
- Starts with `RETIRED_ROOTS = []`.

`test_lazy_exports_resolve`
- For each of `src`, `src.internal.document_index`,
  `src.internal.observability`, `src.internal.utils`,
  `src.model.post_training.grpo` and `src.model.post_training.ppo`:
  `getattr(pkg, name)` for every name in `__all__`.
- Skip the two training packages when torch is missing.

`test_registered_tools_match_snapshot`
- Assert `sorted(t.name for t in tool_knowledge_base())` together with the
  MCP server's registered tool names equals `registered_tools.json`.
- Read `src/internal/mcp_server/` for how to list them.

`test_module_relative_resources_exist`
- For each `RESOURCE_PATHS` entry, import the value and assert `.exists()`.
- Initial entries:
  - `query_optimizer.DEFAULT_ACRONYM_PATH`;
  - the `domain_eval` path at line 108;
  - the license key path in `utils/license.py`;
  - `categories/cli.py`'s `V2_TEST_LABELS`.

  Expose module-level constants where the path is currently inline: a pure
  extraction to a named constant, not a behaviour change. If a resource is
  absent on a clean checkout (e.g. license keys), assert on its directory
  instead and note why.

- [ ] **Step 3: Generate the two snapshots from the current tree and run**

Run: `PYTHONPATH=. pytest tests/regression/test_layout_contract.py -v`
Expected: all PASS. This is the baseline: on `main`'s code the contracts
describe today's behaviour.

- [ ] **Step 4: Commit**

```bash
git add tests/regression/test_layout_contract.py tests/fixtures/layout src
git commit -m "test: freeze routes, entry points, exports and tools before relayout"
```

### Task 2: Absolute imports and the move codemod

**Files:**
- Modify: `pyproject.toml`: `[tool.ruff.lint] extend-select += ["TID252"]` and
  `[tool.ruff.lint.flake8-tidy-imports] ban-relative-imports = "all"`.
- Modify: every `src/**/*.py` with relative imports (ruff autofix), plus the
  six lazy-export maps from Task 1. Their relative strings become absolute
  `src.` strings, and `import_module(name, __name__)` becomes
  `import_module(name)`.
- Create: `bin/move_modules.py`
- Test: `tests/unit/test_move_modules.py`

**Interfaces:**
- Produces: `python bin/move_modules.py MAPFILE [--dry-run]`.
  - MAPFILE lines have the form `old.dotted.module_or_package -> new.dotted.path`.
    `#` comments are allowed.
  - It runs `git mv` on each source (a module `.py` or a package directory,
    creating target parents and `__init__.py`).
  - It then rewrites references in every tracked text file except
    `docs/superpowers/`, which must not rewrite this plan. Three forms are rewritten: dotted
    (`src.a.b`), slash (`src/a/b` and `src/a/b.py`), and quoted strings used
    by `mock.patch`, `monkeypatch.setattr` and `caplog` logger names.
  - Longest source prefix wins, matched on word boundaries.

- [ ] **Step 1: Write failing tests for the codemod's rewrite function `rewrite(text: str, mapping: list[tuple[str, str]]) -> str`**

`bin/` is not a package, so load the module in the test with
`importlib.util.spec_from_file_location("move_modules", "bin/move_modules.py")`.

```python
M = [("src.internal.llm", "src.internal.core.language_model"),
     ("src.internal.llm.multi_llm", "src.internal.core.language_model.litellm_backend")]
def test_longest_prefix_wins():
    assert rewrite("from src.internal.llm.multi_llm import X", M) == "from src.internal.core.language_model.litellm_backend import X"
def test_word_boundary():
    assert rewrite("src.internal.llm_utils", M) == "src.internal.llm_utils"
def test_slash_form():
    assert rewrite("see src/internal/llm/utils.py", M) == "see src/internal/core/language_model/utils.py"
def test_patch_string():
    assert rewrite('patch("src.internal.llm.utils.f")', M) == 'patch("src.internal.core.language_model.utils.f")'
```

- [ ] **Step 2: Run, expect FAIL** (`rewrite` undefined): `PYTHONPATH=. pytest tests/unit/test_move_modules.py -v`

- [ ] **Step 3: Implement `rewrite` and the CLI in `bin/move_modules.py`**

Build one regex per mapping entry, sorted longest-first. Match on
`(?<![\w.])old(?![\w])` for dots and the equivalent for slashes.

- [ ] **Step 4: Convert relative imports**

Run: `ruff check src --select TID252 --fix` after the config change. Then hand
convert the lazy-export maps.
Expected: `ruff check .` is clean and `git grep -nE "^\s*from \.+" -- src` is
empty.

- [ ] **Step 5: Full suite and contracts**

Run: `PYTHONPATH=. pytest -q`
Expected: same pass/skip counts as `main`, plus Task 1–2 tests, and all
contracts PASS.

- [ ] **Step 6: Commit**

```bash
git add -A pyproject.toml src bin/move_modules.py tests/unit/test_move_modules.py
git commit -m "refactor: absolute imports and module-move codemod"
```

---

**Tasks 3–12 share one step pattern.** Each lists its MAPFILE entries and
anything beyond pure moves.

1. Append the task's old roots to `RETIRED_ROOTS`. Run
   `pytest tests/regression/test_layout_contract.py::test_no_retired_paths`
   and expect FAIL listing references.
2. Write the MAPFILE to the scratch directory. Run
   `python bin/move_modules.py MAPFILE`.
3. Do the task-specific edits: splits, renames to `<topic>_<role>.py`,
   resource-path depth fixes, `ENTRY_POINTS` / `RESOURCE_PATHS` updates, and
   logger-name test updates.
4. Audit patch targets: for every moved or split module,
   `git grep -n "patch(\|setattr(" tests` shows targets naming the module
   where the name is looked up now.
5. Run `ruff check . && ruff format --check .` and
   `PYTHONPATH=. pytest -q`. Expect a clean lint, the same counts, and all
   contracts PASS, including the route snapshot unchanged.
6. Commit with the message given in the task.

### Task 3: config, entity constants, pkg

**MAPFILE:**
- `src.internal.configs` → `src.config`
- `src.shared_configs.*` (non-enum modules) → `src.config.*`
- `src.shared_configs.enums`, `src.internal.db.enums`, `src.internal.db.constants` → `src.internal.entity.{shared_enums_entity, db_enums_entity, db_constants_entity}`
- `src.internal.utils` → `src.pkg.utils`
- `src.internal.resilience` → `src.pkg.resilience`

**Extra:** fix the depth of `license.py`'s key path. Retire `src.internal.configs`,
`src.shared_configs`, `src.internal.utils` and `src.internal.resilience`.

**Commit:** `refactor: move config, shared enums and generic helpers`

### Task 4: training and language_model

**MAPFILE:**
- `src.model.pre_training` → `src.training.pre_training`
- `src.model.post_training` → `src.training.post_training`
- `src.model.serving` → `src.internal.core.language_model.serving`
- `src.internal.llm` → `src.internal.core.language_model`

**Extra:**
- Delete the now-empty `src/model/` package if nothing remains.
- Fix `categories/cli.py`'s `parents[4]`.
- `eval-gate.yml` CLI paths are rewritten by the codemod; verify them.
- Retire `src.model` and `src.internal.llm`.

**Commit:** `refactor: move training stack and language model core`

### Task 5: core agent, rag, chat, prompts, routing

**MAPFILE:**
- `src.agents` → `src.internal.core.agent`
- `src.context` → `src.internal.core.rag`
- `src.internal.search` → `src.internal.core.rag.session`
- `src.internal.chat` → `src.internal.core.chat`
- `src.internal.prompts` → `src.internal.core.prompts`
- `src.internal.routing` → `src.internal.core.routing`

**Extra:**
- Rename the colliding `models.py` / `pipeline.py` / `search.py` inside
  `core/rag` to say what they hold: `retrieval_pipeline.py` for
  `context/pipeline.py`, `session_pipeline.py` for `search/pipeline.py`,
  `search_state.py` for `context/search.py`.
- Both pipelines stay, side by side.
- Retire `src.agents`, `src.context`, `src.internal.search`,
  `src.internal.chat`, `src.internal.prompts` and `src.internal.routing`.

**Commit:** `refactor: gather agent and RAG engine under core`

### Task 6: core retrievers, indexing, tools, memory

**MAPFILE:**
- `src.internal.retrieval` → `src.internal.core.retrievers`
- `src.internal.document_index` → `src.internal.core.indexing`
- `src.internal.tools` → `src.internal.core.tools`
- `src.internal.memory` → `src.internal.core.memory`

**Extra:**
- `acronyms.json` moves with `query_optimizer`.
- Fix `domain_eval.py`'s `parents[3]`.
- Update `RESOURCE_PATHS`.
- Retire all four roots.

**Commit:** `refactor: gather retrievers, indexing, tools and memory under core`

### Task 7: entity, extension, exception, middleware

**MAPFILE:**
- `src.internal.db.models` → `src.internal.entity.record_entity` (split by
  topic if over ~300 lines)
- `src.internal.connectors.models` → `src.internal.entity.connector_entity`
- `src.internal.db.engine` → `src.internal.extension.database`, with
  `sql_engine.py` renamed `database_extension.py`
- `src.internal.cache` → `src.internal.extension.cache`
- `src.internal.observability` → `src.internal.extension.observability`
- `src.internal.file_store` → `src.internal.extension.file_store`
- `src.internal.servers.redis` → `src.internal.extension.redis`
- `src.internal.servers.error_handling` → `src.internal.exception`
- `src.internal.servers.middleware` → `src.internal.middleware`
- `src.internal.servers._auth` → `src.internal.middleware.auth_middleware`
  (the guard dependencies)

**Extra:**
- Update the guard allowlist module strings in `servers/web/auth_check.py` for
  `_auth`. The codemod rewrites them; verify.
- Retire each moved root.

**Commit:** `refactor: move records, extensions, exceptions and middleware`

### Task 8: services without routes

**MAPFILE:**
- `src.internal.auth`, `access`, `feature_flags`, `hooks`, `feedback` → `src.internal.service.{auth_service, access_service, feature_flag_service, hook_service, feedback_service}`
  (packages become `<topic>_service.py` modules, or `service/<topic>/` when
  more than one module)
- `src.internal.db.{store,dal,memory,utils}` → `src.internal.service.{store_service, dal_service, memory_store_service, db_utils_service}`
- every `servers/<feature>/*.py` that declares no route and no Pydantic model
  (73 files) → `src.internal.service.<feature>_<name>_service`
- `src.internal.hooks.lifecycle` → `src.internal.task.hook_lifecycle_task`
  (background lifecycle job; fills the spec's `task/` folder)

**Extra:**
- Delete `src/internal/db/` once empty.
- Retire `src.internal.auth`, `src.internal.access`,
  `src.internal.feature_flags`, `src.internal.hooks`,
  `src.internal.feedback` and `src.internal.db`.

**Commit:** `refactor: move route-free logic into service`

### Task 9: schemas

**MAPFILE:**
- every `servers/<feature>/models.py` and other modules holding only Pydantic
  request/response models (24 files) → `src.internal.schema.<feature>_schema`

**Extra:** where a module mixes Pydantic models with routes, leave it for
Tasks 10–12.

**Commit:** `refactor: move request/response models into schema`

### Task 10: enterprise and admin handlers

**Scope:** route modules of `scim`, `billing`, `tenants`, `license`, `users`,
`user_group`, `oauth`, `token_rate_limits`, `limits`, `enterprise_settings`,
`query_history`, `reporting`, `analytics`, `features` (+`hooks`), `settings`,
`manage` and `admin_surface`.

**Each** `servers/<feature>/api.py` → `src.internal.handler.<feature>_handler`.
Then split it:
- route declarations, request parsing, auth dependencies, inline guard calls
  and response shaping stay in the handler;
- other functions move to `src.internal.service.<feature>_service`;
- Pydantic models move to `src.internal.schema.<feature>_schema`.

Guard calls inside route bodies stay first in the handler body.
`create_*_router` factories stay in the handler, keeping guard qualified names.

**Extra:**
- Update every allowlist entry in `auth_check.py` to its new module.
- The route snapshot and the web-app build (auth check) must pass.
- Retire each `src.internal.servers.<feature>`.

**Commit:** `refactor: split enterprise and admin routes into handler/service/schema`

### Task 11: standalone apps and remaining handlers

**MAPFILE / splits:**
- `servers/retrieval/{demo,hybrid,server,rerank}.py`: entry, argparse,
  `uvicorn.run` and app construction → `src.app.http.retrieval_{demo,hybrid,server,rerank}`.
  Routes → `src.internal.handler.retrieval_handler` (and
  `retrieval_eval_handler`, `retrieval_optimize_handler`). Corpus loading →
  service.
- `servers/web_search/{serp,google,browser}.py`: entries →
  `src.app.http.web_search_{serp,google,browser}`. Providers →
  `src.internal.core.retrievers.web_search.*`. Routes →
  `src.internal.handler.web_search_handler`.
- `src.internal.mcp_server.api` → `src.app.http.mcp_app`.
  `mcp_server/tools/*` → `src.internal.handler.mcp_<name>_handler`.
  Non-route mcp modules → service.
- `servers/{query_and_chat,secondary_llm_flows,tools,evals}` route modules →
  handlers, split as in Task 10.

**Extra:**
- Update `ENTRY_POINTS`.
- The registered-tools snapshot must pass: import order for MCP decorators is
  preserved by `mcp_app` importing the handler package.
- `python -m` commands in README, CLAUDE.md and docs are rewritten by the
  codemod; verify each still runs (`--help`).
- Retire `src.internal.servers.retrieval`, `web_search`, `query_and_chat`,
  `secondary_llm_flows`, `tools`, `evals` and `src.internal.mcp_server`.

**Commit:** `refactor: move standalone apps to app/http and split their routes`

### Task 12: the web app

**Splits of `servers/web/app.py` (3,650 lines) and its siblings:**
- `create_web_app` and its lifespan → `src.app.http.web_app`. The `app`
  object keeps the same attribute name, so
  `uvicorn src.app.http.web_app:app` works.
- the `include_router` list → `src.internal.router.web_router`:
  `register_web_routers(app: FastAPI, settings, db, ...) -> None`, with the
  arguments `create_web_app` passes today.
- route functions defined inline in `app.py` → `src.internal.handler.<topic>_handler`.
  Topics are the builder's call; group by URL prefix.
- logic → `src.internal.service.<topic>_service`, under the guard rule from
  Task 10.
- `servers/web/auth_check.py` → `src.internal.router.route_auth_check`.
- `run_driver` → `src.internal.task.run_driver_task` (background agent runs).
- `ws_channel` and `readiness` → handlers. `seeding`,
  `datasets`, `dataset_files`, `plain_chat_runner`, `tool_agent_runner`,
  `tool_approval`, `request_capture*` and `static` → services or extensions by
  role. `intent/` → `src.internal.core.routing.intent`.

**Extra:**
- `Dockerfile`, compose files, `ci.yml`, README and CLAUDE.md now say
  `src.app.http.web_app:app`.
- Delete `src/internal/servers/` once empty.
- Retire `src.internal.servers`.

**Commit:** `refactor: split the web app into app/http, router, handlers and services`

### Task 13: Finish and verify

**Files:**
- Delete: `bin/move_modules.py`, `tests/unit/test_move_modules.py`
- Modify: `tests/regression/test_layout_contract.py` (add the naming rule test)
- Modify: `.claude/CLAUDE.md`. Rewrite its Architecture section to the folder
  rule and target tree from the spec, beyond the codemod's path edits.

- [ ] **Step 1: Write `test_layer_file_naming`**

Every `.py` in `src/internal/{handler,service,schema,entity,extension,task}` (not
`__init__.py`, and not inside a `<topic>/` subpackage) must end in
`_handler.py`, `_service.py`, `_schema.py`, `_entity.py`, `_extension.py` or
`_task.py` respectively.

- [ ] **Step 2: Run it; fix any misnamed file with the codemod, then rerun**

Run: `PYTHONPATH=. pytest tests/regression/test_layout_contract.py -v`
Expected: all PASS.

- [ ] **Step 3: Delete the codemod and its test**

Run: `git grep -n move_modules` and expect only this plan to mention it.

- [ ] **Step 4: Full verification**

Run these, and expect:
- `PYTHONPATH=. pytest -q` (torch installed): counts equal to `main`'s plus
  the new contract tests.
- `ruff check . && ruff format --check .`: clean.
- `docker build -f Dockerfile .`, then run the image and request `/health`:
  200.
- Each `ENTRY_POINTS` server started with `--help`: exits 0.

- [ ] **Step 5: Commit, push, open the PR, watch CI to green**

```bash
git commit -am "refactor: finish relayout; naming rule; CLAUDE.md architecture"
git push -u origin refactor/repo-layout-mirror
```

The PR body notes:
- logger names change;
- tests got import updates only;
- the two search pipelines now sit side by side in `core/rag/` as a follow-up
  to merge.
