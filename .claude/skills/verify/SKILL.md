---
name: verify
description: Run Agentic Search from a fresh clone and check a change the way a user would meet it, over HTTP and in a headless browser, using only the bundled test data. Use after any change to the backend or its API, before saying it works, or when asked to run, demo or screenshot the app.
---

# Verify a change in the running app

Unit tests do not replace this. Start the real server, use the affected feature,
see one request fail the way it should, and show the output.

No API key, model, Docker, Redis or `.env` is needed. Run every command from the
repository root. Requires `git`, `curl` and [uv](https://docs.astral.sh/uv/)
(it downloads Python 3.12 if missing); the browser check also needs Node.js and Yarn.

## 1. Install

```bash
uv venv --allow-existing --python 3.12 .venv
uv pip install -p .venv -r requirements-unit-test.txt -e .
```

This is the set CI installs. It leaves out torch, so the startup log says
`embedding model unavailable — semantic tier disabled` with a traceback for
`sentence_transformers`. That is expected here.

## 2. Start

```bash
.claude/skills/verify/scripts/stack.sh start
```

It waits for `/ready`, then prints the URL and the log path. Every start uses a
new database and a fresh copy of the 20-document test corpus under
`/tmp/agentic-search-verify`, so the checkout stays clean. Python code is not
reloaded: run `start` again after each edit.

If port 7860 is taken, `export PORT=7861` before this and every later step.

Do not use `bin/run_web_stack.sh` for this: it needs a `SERP_API_KEY` and reads `.env`.

## 3. Import the test data and run the main journey

```bash
.venv/bin/python .claude/skills/verify/scripts/smoke.py
```

It registers an admin and a basic user, imports the test corpus, uploads a
document, and checks that a question finds it. Then it makes the requests that
must fail. Each line shows the status and the start of the response; the exit
code is 1 if any check fails. The first user registered becomes the admin, so run
`start` again before repeating it.

To import by hand (the sign-in form takes `username`, not `email`):

```bash
URL=http://127.0.0.1:${PORT:-7860}; JAR=/tmp/agentic-search-verify/cookies
curl -s -c $JAR $URL/auth/login -d 'username=admin@example.com&password=verify-only-password'
echo '{"id":"n1","title":"My note","contents":"Quokkas nap at noon."}' > /tmp/agentic-search-verify/note.jsonl
curl -s -b $JAR $URL/api/datasets/demo/documents -F files=@/tmp/agentic-search-verify/note.jsonl
sleep 1
curl -s $URL/api/agent -H 'Content-Type: application/json' -d '{"query": "when do quokkas nap?"}'
```

Uploads are processed in the background: a `202` only means accepted. Whether it
worked is at `/api/datasets/demo/documents/batch/<batch>`.

## 4. Exercise what changed

The journey above is the baseline, not the verification of your change. Find the
row for the change, make the request that reaches the changed code, and make one
that must fail.

| Changed | Use it | Must fail |
| --- | --- | --- |
| Search, ranking, retrieval | `POST /api/agent` `{"query": "what is FAISS?"}`: check the titles and their order | `{"query": "zzqx flarn"}` returns no documents |
| Agent request handling | The same with the changed field, and `POST /api/agent/stream` | `{"query": "hi", "mode": "bogus"}` gives 422 |
| Datasets, uploads | Upload, poll the batch, then `POST /api/datasets/demo/hit` `{"query": "..."}` | A malformed `.jsonl` ends in `error`; a `.exe` gives 422 |
| Sign-in, permissions | Register, sign in, `GET /me` | Wrong password 400, signed out 401, basic user 403 |
| Storage, sessions | Ask, then `GET /api/sessions/<session_id>` | An unknown session id gives 404 |
| Pages, API shapes the UI reads | Step 5 | The wrong-password step there |

For a bug fix, first reproduce the bug on the old code, then show the same request
succeeding. If the change adds a rule or a check, the failing request must be the
one it rejects. If nothing here reaches the changed code (model loops, training,
Redis, external search), say so and name what was not verified.

## 5. Check in a browser

The UI is a separate repository. Build it once, then let the backend serve it:

```bash
[ -d /tmp/Agentic-Search-UI ] || git clone --depth 1 https://github.com/lingduoduo/Agentic-Search-UI.git /tmp/Agentic-Search-UI
(cd /tmp/Agentic-Search-UI && yarn install --frozen-lockfile && yarn build && npx playwright install --with-deps chromium)
.claude/skills/verify/scripts/stack.sh start /tmp/Agentic-Search-UI/dist
.venv/bin/python .claude/skills/verify/scripts/smoke.py
(cd /tmp/Agentic-Search-UI && node "$OLDPWD/.claude/skills/verify/scripts/ui_check.cjs")
```

It saves a screenshot per step. Open them: a step can pass on a page that looks broken.
For a UI change, add a step that uses it.

Without a SerpAPI key, the Search page also lists a `Search error` card saying that
`SERP_API_KEY` is required. Any other error on a page is a finding.

## 6. Stop

```bash
.claude/skills/verify/scripts/stack.sh stop
git status --short
```

Only your own edits should be listed.

## Report

Show, do not summarize:

- the command and its real output for the changed feature and for the failing request
- the `smoke.py` result line, and the screenshots if the UI was involved
- any traceback in `/tmp/agentic-search-verify/server.log` other than the one in step 1
- anything slow, or that passed only on a retry, and what was not verified
