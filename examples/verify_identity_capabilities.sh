#!/usr/bin/env bash
# Proves identity shapes results against a retrieval server that ignores
# filters, so enforcement is the web layer's, not the server's.
#
# retrieval_demo.py honours access_acl on its own since #490, which would make a pass
# here prove only that *something* in the stack enforces -- the run would stay
# green with the web layer's enforcement deleted. --ignore-acl turns that
# second layer off so this script keeps testing the one it names.
#
# Usage: examples/verify_identity_capabilities.sh
set -euo pipefail

for port in 8001 7860; do
  if lsof -i ":$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "FAIL: port $port is already in use; refusing to test against a stale server" >&2
    exit 1
  fi
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"; kill $(jobs -p) 2>/dev/null || true' EXIT

cat > "$WORK/corpus.jsonl" <<'JSON'
{"id": "pub_1", "title": "Zebra Handbook", "contents": "Zebra migration patterns.", "metadata": {"acl": ["public"]}}
{"id": "sec_1", "title": "Zebra Handbook", "contents": "Zebra confidential notes.", "metadata": {"acl": ["user:someone_else"]}}
JSON

PYTHONPATH=src:. python3 -m src.app.http.retrieval_demo \
  --corpus_path "$WORK/corpus.jsonl" --port 8001 --ignore-acl \
  >"$WORK/retrieval.log" 2>&1 &
# SEARCH_AGENT_MODEL= (explicit empty), not `env -u SEARCH_AGENT_MODEL`: the
# web app calls dotenv's load_dotenv() with its override=False default, which
# skips any key already present in os.environ but repopulates one that is
# merely absent. `env -u` makes it absent, so a developer .env that sets
# SEARCH_AGENT_MODEL silently wins anyway and the tool-agent leg below tries
# to load a real model. An explicit empty value counts as "already present"
# and survives.
#
# `${SEARCH_AGENT_MODEL-}` keeps that property (the key is always present, so
# .env never wins) while letting a caller who exports one opt into the
# tool-agent leg below, which otherwise SKIPs:
#   SEARCH_AGENT_MODEL=Qwen/Qwen2.5-1.5B-Instruct examples/verify_identity_capabilities.sh
SEARCH_AGENT_MODEL="${SEARCH_AGENT_MODEL-}" PYTHONPATH=src:. \
  AGENTIC_SEARCH_WEB_DB_PATH="$WORK/web.db" \
  python3 -m uvicorn src.internal.servers.web.app:app \
  --host 127.0.0.1 --port 7860 >"$WORK/web.log" 2>&1 &

for _ in $(seq 1 60); do
  curl -sf -m 2 http://127.0.0.1:7860/admin/tools >/dev/null 2>&1 && break
  sleep 1
done

ask() {  # $1 = output file, $2... = extra curl args
  local out="$1"; shift
  curl -s -m 120 "$@" -X POST http://127.0.0.1:7860/api/agent \
    -H 'Content-Type: application/json' \
    -d '{"query":"Zebra Handbook"}' -o "$out"
}

# This leg is weaker than the retrieval-route check above and cannot be made
# as strong without an API-response change out of scope here: it inspects
# `answer` (free text the model wrote) and `tool_calls[].result_summary`, but
# result_summary collapses any list-shaped tool result (which is what the
# corpus search returns) down to a bare "<N> items" count -- it structurally
# never contains document content. So this leg can only catch a leak that the
# model chooses to quote into its own `answer`. Unlike the retrieval leg,
# which reads structured documents and cannot miss a leak that's present, a
# PASS here is model-dependent, not a deterministic guarantee.
tool_leg() {  # $1 = output file, $2... = extra curl args; prints the HTTP status
  local out="$1"; shift
  # `|| true`, because this runs inside `$(...)`: a curl failure (most likely
  # the 180s timeout, since the first request also pays for loading the model)
  # exits non-zero, and `set -e` then kills the whole script from inside the
  # substitution having printed nothing at all -- which reads exactly like a
  # clean run to anyone looking at the tail. Report curl's 000 instead and let
  # the check below say so out loud.
  curl -s -m 180 -o "$out" -w '%{http_code}' "$@" \
    -X POST http://127.0.0.1:7860/tool/send-tool-message \
    -H 'Content-Type: application/json' \
    -d '{"message":"Search the corpus for Zebra Handbook","stream":false}' || true
}

ask "$WORK/anon.json"
curl -s -X POST http://127.0.0.1:7860/auth/register -H 'Content-Type: application/json' \
  -d '{"email":"dev@localhost","username":"dev","password":"devpass"}' >/dev/null
curl -s -c "$WORK/ck.txt" -X POST http://127.0.0.1:7860/auth/login \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'username=dev@localhost&password=devpass' >/dev/null
me_status=$(curl -s -o "$WORK/me.json" -w '%{http_code}' -b "$WORK/ck.txt" http://127.0.0.1:7860/me)
ask "$WORK/auth.json" -b "$WORK/ck.txt"

python3 - "$WORK/anon.json" "$WORK/auth.json" "$WORK/me.json" "$me_status" <<'PY'
import json, sys

anon_path, auth_path, me_path, me_status = sys.argv[1:5]

def leaked(path):
    docs = json.load(open(path)).get("documents") or []
    return any("confidential" in (d.get("content") or "").lower() for d in docs)

def reached_internal_corpus(path):
    docs = json.load(open(path)).get("documents") or []
    return any("migration" in (d.get("content") or "").lower() for d in docs)

# Positive control 1: the internal corpus (not an empty result set, and not
# an external-search fallback) actually answered the query. Without this, the
# leak check below passes vacuously whenever nothing reached the corpus at
# all -- which is exactly the failure mode this script exists to catch.
if not reached_internal_corpus(anon_path):
    raise SystemExit(
        "FAIL: internal-search control failed -- no document from the local "
        "corpus (expected content containing 'migration') was returned for "
        "the anonymous request; the leak check would be meaningless if the "
        "query never reached internal retrieval."
    )

# Positive control 2: the "signed-in" request is genuinely authenticated. If
# login silently failed, `ask ... -b ck.txt` is just a second anonymous
# request and the anon-vs-signed-in comparison proves nothing.
if me_status != "200":
    raise SystemExit(
        f"FAIL: auth control failed -- GET /me returned {me_status}, not "
        "200; login did not succeed."
    )
if not json.load(open(me_path)).get("id"):
    raise SystemExit(
        "FAIL: auth control failed -- GET /me returned 200 but no user id."
    )

anon, auth = (leaked(p) for p in (anon_path, auth_path))
print(f"anonymous sees the restricted document: {anon}")
print(f"signed-in  sees the restricted document: {auth}")
if anon or auth:
    raise SystemExit("FAIL: a restricted document leaked")
print("PASS: neither identity can read another user's document")
PY

tool_anon_status=$(tool_leg "$WORK/tool_anon.json")
tool_auth_status=$(tool_leg "$WORK/tool_auth.json" -b "$WORK/ck.txt")

python3 - "$WORK/tool_anon.json" "$WORK/tool_auth.json" "$tool_anon_status" "$tool_auth_status" <<'PY'
import json, sys

anon_path, auth_path, anon_status, auth_status = sys.argv[1:5]

def tool_leaked(path):
    data = json.load(open(path))
    text = data.get("answer") or ""
    for call in data.get("tool_calls") or []:
        text += " " + (call.get("result_summary") or "")
    return "confidential" in text.lower()

if "000" in (anon_status, auth_status):
    raise SystemExit(
        "FAIL: tool-agent leg did not complete -- curl got no HTTP response "
        f"(anon={anon_status}, auth={auth_status}). The local model is "
        "probably slower than the 180s timeout; this is a broken check, not "
        "a passing one."
    )
if anon_status == "400" and auth_status == "400":
    print("SKIP: tool-agent leg needs SEARCH_AGENT_MODEL")
elif anon_status == "400" or auth_status == "400":
    raise SystemExit(
        "FAIL: tool-agent leg got inconsistent responses -- one request was "
        f"400 (no local model configured) and the other was not "
        f"(anon={anon_status}, auth={auth_status}); a single server process "
        "should answer both the same way."
    )
else:
    anon_leak = tool_leaked(anon_path)
    auth_leak = tool_leaked(auth_path)
    print(f"tool-agent anonymous sees the restricted document: {anon_leak}")
    print(f"tool-agent signed-in  sees the restricted document: {auth_leak}")
    if anon_leak or auth_leak:
        raise SystemExit(
            "FAIL: a restricted document leaked via the tool-agent surface"
        )
    print(
        "PASS (model-dependent): the tool agent did not surface another "
        "user's document"
    )
PY
