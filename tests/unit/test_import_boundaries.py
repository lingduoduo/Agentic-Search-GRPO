"""Import directions that .claude/CLAUDE.md states as hard rules.

Imports are read from the syntax tree, so nothing is executed, torch is not
needed, and lazy or type-checking imports count too.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
INTERNAL = "src.internal"
GRPO = "src.training.post_training.grpo"
DPO = "src.training.post_training.dpo"

LOWER_LAYERS = ("core", "entity", "extension", "schema", "service", "task")
ENTRY_LAYERS = (f"{INTERNAL}.handler", f"{INTERNAL}.router", "src.app")


def _imports(source: str, package: str) -> set[str]:
    """Absolute dotted names imported by ``source``, a module in ``package``."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                parent = parts[: len(parts) - node.level + 1]
                base = ".".join([*parent, base] if base else parent)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def _violations(target: str, forbidden: tuple[str, ...]) -> list[str]:
    path = REPO_ROOT / target.replace(".", "/")
    files = sorted(path.rglob("*.py")) if path.is_dir() else [path.with_suffix(".py")]
    assert files, f"no Python files under {target}"
    found = []
    for file in files:
        relative = file.relative_to(REPO_ROOT)
        package = ".".join(relative.parent.parts)
        for name in sorted(_imports(file.read_text(encoding="utf-8"), package)):
            if any(name == f or name.startswith(f"{f}.") for f in forbidden):
                found.append(f"{relative} imports {name}")
    return found


@pytest.mark.parametrize("layer", LOWER_LAYERS)
def test_lower_layers_do_not_import_entry_layers(layer: str):
    assert not _violations(f"{INTERNAL}.{layer}", ENTRY_LAYERS)


def test_handlers_do_not_import_app():
    assert not _violations(f"{INTERNAL}.handler", ("src.app",))


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("algorithms", (f"{GRPO}.generation", f"{GRPO}.training")),
        ("core_algos", (f"{GRPO}.generation", f"{GRPO}.training")),
        ("generation", (f"{GRPO}.training",)),
    ],
)
def test_grpo_modules_do_not_import_upwards(module: str, forbidden: tuple[str, ...]):
    assert not _violations(f"{GRPO}.{module}", forbidden)


def test_dpo_does_not_import_grpo_trainers():
    assert not _violations(DPO, (f"{GRPO}.training",))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import src.app.http.web_app", "src.app.http.web_app"),
        ("from src.internal import handler", "src.internal.handler"),
        ("from ..handler import chat_handler", "src.internal.handler.chat_handler"),
        ("from .. import router", "src.internal.router"),
        ("def f():\n    from src.app import http", "src.app.http"),
    ],
)
def test_import_reader_resolves_every_import_form(source: str, expected: str):
    assert expected in _imports(source, "src.internal.service")
