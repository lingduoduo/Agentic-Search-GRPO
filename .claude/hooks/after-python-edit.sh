#!/bin/bash
# PostToolUse hook for Write|Edit: format the edited Python file, then run the
# unit tests that match it. Claude Code sends the tool call as JSON on stdin.
# Exit 2 reports the output back to Claude; the edit itself is already saved.
file=$(python3 -c 'import json, sys; print(json.load(sys.stdin).get("tool_input", {}).get("file_path", ""))') || exit 0
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 0
case "$file" in
  "$PWD"/*.py) ;;
  *) exit 0 ;;
esac
[ -f "$file" ] || exit 0

if command -v ruff >/dev/null; then
  output=$(ruff check --fix "$file" && ruff format "$file") || { echo "$output" >&2; exit 2; }
fi

name=$(basename "$file" .py)
case "$name" in
  test_*) tests="$file" ;;
  *) tests=$(find tests/unit -name "test_$name.py" | head -1) ;;
esac
case "$tests" in
  ""|*/tests/integration/*) exit 0 ;;
esac
output=$(python3 -m pytest "$tests" -x -q --tb=short 2>&1) || { echo "$output" | tail -20 >&2; exit 2; }
