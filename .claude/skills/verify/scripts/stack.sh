#!/usr/bin/env bash
# Start or stop the web backend for verification: bundled test corpus, no API
# keys, no model, a new database each time.
#
#   stack.sh start [UI_DIST]   UI_DIST: a built Agentic-Search-UI dist/ to serve
#   stack.sh stop
#
# PORT (default 7860) and VERIFY_DIR (default /tmp/agentic-search-verify) can be
# set. Everything written goes to VERIFY_DIR; the server runs on a copy of the
# corpus there because importing a dataset rewrites data/corpora.json.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
DIR="${VERIFY_DIR:-/tmp/agentic-search-verify}"
PORT="${PORT:-7860}"
URL="http://127.0.0.1:$PORT"

stop() {
  [ -f "$DIR/server.pid" ] || return 0
  local pid; pid="$(cat "$DIR/server.pid")"
  # The PID may have been reused since: only stop our own server.
  # Read /proc first: minimal Linux images have no ps.
  if { tr '\0' ' ' < "/proc/$pid/cmdline" || ps -p "$pid" -o command=; } 2>/dev/null \
    | grep -q "src.app.http.web_app:app"; then
    kill "$pid"
    for _ in $(seq 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
  fi
  rm -f "$DIR/server.pid"
}

start() {
  local dist=""
  if [ -n "${1:-}" ]; then
    [ -f "$1/index.html" ] || { echo "No index.html in $1: build the UI first." >&2; exit 1; }
    dist="$(cd "$1" && pwd)"
  fi
  [ -x "$ROOT/.venv/bin/uvicorn" ] || { echo "No $ROOT/.venv: run the install step first." >&2; exit 1; }
  stop
  if curl -s -o /dev/null --max-time 2 "$URL/health"; then
    echo "Port $PORT is already in use by another server. Set PORT to a free one." >&2; exit 1
  fi
  mkdir -p "$DIR"
  rm -rf "$DIR/run"
  mkdir -p "$DIR/run/data"
  cp "$ROOT/data/corpus.jsonl" "$ROOT/data/corpora.json" "$DIR/run/data/"
  cd "$DIR/run"
  # env -i keeps API keys and settings in your shell from reaching the server.
  nohup env -i PATH="$PATH" HOME="$DIR/run" PYTHONPATH="$ROOT/src:$ROOT" \
    AGENTIC_SEARCH_EMBEDDED_RETRIEVAL=demo \
    AGENTIC_SEARCH_WEB_PORT="$PORT" \
    AGENTIC_SEARCH_WEB_DB_PATH="$DIR/run/app.db" \
    AGENTIC_SEARCH_FRONTEND_DIST="$dist" \
    "$ROOT/.venv/bin/uvicorn" src.app.http.web_app:app --host 127.0.0.1 --port "$PORT" \
    > "$DIR/server.log" 2>&1 < /dev/null &
  echo $! > "$DIR/server.pid"
  local began=$SECONDS
  while ! curl -sf --max-time 5 "$URL/ready" > /dev/null; do
    if ! kill -0 "$(cat "$DIR/server.pid")" 2>/dev/null || [ $((SECONDS - began)) -ge 120 ]; then
      echo "The server did not become ready. Last log lines:" >&2
      tail -20 "$DIR/server.log" >&2
      exit 1
    fi
    sleep 0.5
  done
  echo "Ready at $URL after $((SECONDS - began))s. Log: $DIR/server.log"
}

case "${1:-}" in
  start) start "${2:-}" ;;
  stop) stop; echo "Stopped." ;;
  *) echo "Usage: stack.sh start [UI_DIST] | stop" >&2; exit 2 ;;
esac
