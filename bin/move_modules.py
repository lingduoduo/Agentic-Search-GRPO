#!/usr/bin/env python3
"""Move Python modules/packages with ``git mv`` and rewrite every reference.

Usage: python bin/move_modules.py MAPFILE [--dry-run]

MAPFILE lines look like ``old.dotted.path -> new.dotted.path`` (``#`` starts a
comment). Each source is a module (``a/b.py``) or a package (``a/b/``). Run it
from inside the repository. References are rewritten in every tracked text file
except the paths in ``EXCLUDED``. Two spellings are rewritten: dotted
(``src.a.b``, which also covers quoted ``mock.patch`` / ``monkeypatch.setattr``
/ logger-name strings) and slash (``src/a/b`` and ``src/a/b.py``).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# Repo-relative prefixes whose files are never rewritten: plans/specs/archives
# keep the historical paths, and the retired-roots fixture must keep naming the
# OLD paths so the guard test can detect stragglers.
EXCLUDED = ("docs/superpowers/", "tests/fixtures/layout/retired_roots.txt")


def _build_pattern(
    mapping: list[tuple[str, str]],
) -> tuple[re.Pattern[str], dict[str, str]]:
    lookup: dict[str, str] = {}
    for old, new in mapping:
        lookup[old] = new
        lookup[old.replace(".", "/")] = new.replace(".", "/")

    # Longest source first, so the most specific mapping wins the alternation.
    def alternation(keys: list[str]) -> str:
        return "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))

    dotted = alternation([old for old, _ in mapping])
    slashed = alternation([old.replace(".", "/") for old, _ in mapping])
    # Dotted form: not preceded by a word char or dot. Slash form: not preceded
    # by a word char or hyphen (so ``./src/x`` and ``$ROOT/src/x`` match).
    # Neither may be followed by a word char (``llm`` must not match ``llm_utils``).
    pattern = re.compile(rf"(?<![\w.])(?:{dotted})(?!\w)|(?<![\w-])(?:{slashed})(?!\w)")
    return pattern, lookup


def rewrite_count(text: str, mapping: list[tuple[str, str]]) -> tuple[str, int]:
    if not mapping:
        return text, 0
    pattern, lookup = _build_pattern(mapping)
    return pattern.subn(lambda m: lookup[m.group(0)], text)


def rewrite(text: str, mapping: list[tuple[str, str]]) -> str:
    return rewrite_count(text, mapping)[0]


def parse_mapfile(text: str) -> list[tuple[str, str]]:
    mapping: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        old, sep, new = (part.strip() for part in line.partition("->"))
        if not sep or not old or not new:
            raise ValueError(f"bad mapfile line: {raw!r}")
        mapping.append((old, new))
    return mapping


def _source_path(root: Path, dotted: str) -> Path | None:
    base = root / dotted.replace(".", "/")
    if base.is_dir():
        return base
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def _target_path(root: Path, dotted: str, is_dir: bool) -> Path:
    base = root / dotted.replace(".", "/")
    return base if is_dir else base.with_suffix(".py")


def _target_exists(root: Path, dotted: str) -> bool:
    base = root / dotted.replace(".", "/")
    return base.exists() or base.with_suffix(".py").exists()


def _current_dotted(dotted: str, done: list[tuple[str, str]]) -> str:
    """Where ``dotted`` lives now, after the moves in ``done`` ran."""
    for old, new in sorted(done, key=lambda p: len(p[0]), reverse=True):
        if dotted == old or dotted.startswith(old + "."):
            return new + dotted[len(old) :]
    return dotted


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def _is_excluded(rel: str) -> bool:
    return rel.startswith(EXCLUDED)


def _ensure_packages(root: Path, parent: Path) -> None:
    missing = []
    cur = parent
    while cur != root and not cur.exists():
        missing.append(cur)
        cur = cur.parent
    for d in reversed(missing):
        d.mkdir()
        init = d / "__init__.py"
        init.write_text("")
        _git(root, "add", str(init.relative_to(root)))


def run(mapping: list[tuple[str, str]], root: Path, dry_run: bool) -> int:
    # Validate against the untouched tree before changing anything.
    for old, new in mapping:
        src = _source_path(root, old)
        if src is None:
            print(f"error: source does not exist: {old}", file=sys.stderr)
            return 1
        if _target_exists(root, new):
            print(f"error: target already exists: {new}", file=sys.stderr)
            return 1

    # Shorter sources first so a package moves before modules nested in it;
    # a nested source is then looked up at its post-move location.
    ordered = sorted(mapping, key=lambda p: len(p[0]))
    done: list[tuple[str, str]] = []
    for old, new in ordered:
        src = _source_path(root, _current_dotted(old, done))
        if src is None and dry_run:  # nothing moved yet; use the validated original
            src = _source_path(root, old)
        if src is None:
            print(f"error: source does not exist: {old}", file=sys.stderr)
            return 1
        dst = _target_path(root, new, src.is_dir())
        if _target_exists(root, new) and not dry_run:
            print(f"error: target already exists: {new}", file=sys.stderr)
            return 1
        print(f"move {src.relative_to(root)} -> {dst.relative_to(root)}")
        if not dry_run:
            _ensure_packages(root, dst.parent)
            _git(root, "mv", str(src.relative_to(root)), str(dst.relative_to(root)))
        done.append((old, new))

    total = 0
    for rel in _git(root, "ls-files", "-z").split("\0"):
        if not rel or _is_excluded(rel):
            continue
        path = root / rel
        if not path.is_file() or path.is_symlink():
            continue
        try:
            with path.open(encoding="utf-8", newline="") as fh:
                text = fh.read()
        except (UnicodeDecodeError, OSError):
            continue
        new_text, count = rewrite_count(text, mapping)
        if count:
            total += count
            print(f"rewrite {rel}: {count}")
            if not dry_run:
                with path.open("w", encoding="utf-8", newline="") as fh:
                    fh.write(new_text)
    print(f"{'would rewrite' if dry_run else 'rewrote'} {total} reference(s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mapfile")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        mapping = parse_mapfile(Path(args.mapfile).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    return run(mapping, root, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
