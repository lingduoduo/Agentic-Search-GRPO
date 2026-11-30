"""Behaviour contract for the layout reorganisation.

Everything here describes what the codebase does today, independent of where
modules live. Moving a module means editing ``ENTRY_POINTS`` / ``RESOURCE_PATHS``
(and ``tests/fixtures/layout/retired_roots.txt``); no assertion below should
need to change otherwise.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "layout"
RETIRED_ROOTS_FILE = FIXTURES / "retired_roots.txt"

# name -> (module, attribute). The attribute is a FastAPI app or a callable
# returning one; ``_factory_args`` supplies what a factory needs to be called.
ENTRY_POINTS: dict[str, tuple[str, str]] = {
    "web": ("src.app.http.web_app", "create_web_app"),
    "demo": ("src.app.http.retrieval_demo", "create_app"),
    "hybrid": ("src.app.http.retrieval_hybrid", "create_app"),
    "server": ("src.app.http.retrieval_server", "create_app"),
    "rerank": ("src.app.http.retrieval_rerank", "create_app"),
    "serp": ("src.app.http.web_search_serp", "create_app"),
    "google": ("src.app.http.web_search_google", "create_app"),
    "browser": ("src.app.http.web_search_browser", "create_app"),
    "mcp": ("src.app.http.mcp_app", "mcp_app"),
}

# (module, attribute) whose value is a Path that must exist.
RESOURCE_PATHS: list[tuple[str, str]] = [
    ("src.internal.core.retrievers.query_optimizer", "DEFAULT_ACRONYM_PATH"),
    ("src.internal.core.retrievers.domain_eval", "DEFAULT_LABELS_PATH"),
    ("src.training.pre_training.categories.cli", "V2_TEST_LABELS"),
]

# Like RESOURCE_PATHS, but the file need not exist: the license public key is
# deployment-supplied and absent on a clean checkout. Its parent directory must
# still be exactly ``<src package>/keys``, which pins the relative depth.
RESOURCE_PARENT_DIRS: list[tuple[str, str]] = [
    ("src.pkg.utils.license", "_LICENSE_PUBLIC_KEY_PATH"),
]

LAZY_EXPORT_PACKAGES = [
    "src",
    "src.internal.core.indexing",
    "src.internal.extension.observability",
    "src.pkg.utils",
    "src.training.post_training.grpo",
    "src.training.post_training.ppo",
]
# Attribute holding the names each package's ``__getattr__`` serves lazily.
# ``indexing`` has no ``__all__``, so its names come only from this map.
LAZY_EXPORT_MAPS = {
    "src": "_LAZY_EXPORTS",
    "src.internal.core.indexing": "_BUILDER_EXPORTS",
    "src.internal.extension.observability": "_LAZY",
    "src.pkg.utils": "_LAZY_EXPORTS",
    "src.training.post_training.grpo": "_LAZY_EXPORTS",
    "src.training.post_training.ppo": "_LAZY_EXPORTS",
}
# ``src`` serves lazy exports that reach torch-only modules, so it needs torch too.
TORCH_PACKAGES = {
    "src",
    "src.training.post_training.grpo",
    "src.training.post_training.ppo",
}

# Specs, plans and archives are historical records and keep the old paths; the
# test file and the roots file name the roots on purpose.
RETIRED_PATH_EXCLUDES = [
    "docs/superpowers/",
    "tests/regression/test_layout_contract.py",
    "tests/fixtures/layout/retired_roots.txt",
]


def _load(module: str, attr: str):
    return getattr(importlib.import_module(module), attr)


def _route_pairs(app: FastAPI) -> list[tuple[str, str]]:
    return sorted(
        {
            (method, route.path)
            for route in app.routes
            for method in getattr(route, "methods", {"WS"})
        }
    )


def _factory_args(name: str, monkeypatch) -> tuple[tuple, dict]:
    """Arguments that let each factory build without network or model files."""
    if name in ("demo", "hybrid"):
        from src.internal.core.retrievers.tfidf import TfidfRetriever

        sparse = TfidfRetriever.from_docs([{"id": "1", "contents": "alpha beta"}])
        if name == "demo":
            return (sparse,), {}
        return (), {"dense": None, "sparse": sparse}
    if name == "server":
        return (), {"service": MagicMock()}
    if name == "rerank":
        from src.app.http import retrieval_rerank as rerank

        monkeypatch.setattr(rerank, "get_reranker", lambda config: MagicMock())
        return (rerank.RerankerConfig(),), {}
    if name == "serp":
        from src.internal.core.retrievers.web_search.serp import SerpSearchConfig

        return (SerpSearchConfig(serp_api_key="k"),), {}
    if name == "google":
        from src.internal.core.retrievers.web_search import google
        from src.internal.core.retrievers.web_search.google import OnlineSearchConfig

        # The client library is optional; the app must build without it.
        monkeypatch.setattr(google, "_require_google_build", lambda: MagicMock())
        return (OnlineSearchConfig(api_key="k", cse_id="c"),), {}
    if name == "browser":
        from src.internal.core.retrievers.web_search.browser import BrowserSearchConfig

        return (BrowserSearchConfig(),), {}
    return (), {}


def test_web_routes_match_snapshot():
    from src.app.http.web_app import create_web_app

    expected = [
        tuple(pair) for pair in json.loads((FIXTURES / "web_routes.json").read_text())
    ]
    assert _route_pairs(create_web_app()) == expected


@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_entry_points_build(name, monkeypatch):
    module, attr = ENTRY_POINTS[name]
    target = _load(module, attr)
    if isinstance(target, FastAPI):
        return
    assert callable(target), f"{module}.{attr} is neither a FastAPI app nor callable"
    args, kwargs = _factory_args(name, monkeypatch)
    assert isinstance(target(*args, **kwargs), FastAPI)


def _retired_roots() -> list[str]:
    return [
        line.strip()
        for line in RETIRED_ROOTS_FILE.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _git_grep(pattern: str, *, word: bool) -> list[str]:
    cmd = ["git", "grep", "-nF"] + (["-w"] if word else []) + ["-e", pattern]
    cmd += ["--", "."] + [f":(exclude){p}" for p in RETIRED_PATH_EXCLUDES]
    result = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode in (0, 1), result.stderr
    return result.stdout.splitlines()


def test_no_retired_paths():
    hits: list[str] = []
    for root in _retired_roots():
        hits += [f"[{root}] {h}" for h in _git_grep(root, word=True)]
        hits += [f"[{root}] {h}" for h in _git_grep(root.replace(".", "/"), word=True)]
    assert not hits, "retired module paths still referenced:\n" + "\n".join(hits)


@pytest.mark.parametrize("package", LAZY_EXPORT_PACKAGES)
def test_lazy_exports_resolve(package):
    if package in TORCH_PACKAGES:
        pytest.importorskip("torch")
    pkg = importlib.import_module(package)
    names = set(getattr(pkg, "__all__", [])) | set(
        getattr(pkg, LAZY_EXPORT_MAPS[package])
    )
    assert names, f"{package} serves no lazy exports"
    for name in sorted(names):
        getattr(pkg, name)


def _registered_tool_names() -> list[str]:
    from src.app.http.mcp_app import mcp_server
    from src.internal.core.tools.knowledge_base import tool_knowledge_base

    return sorted(
        [f"knowledge_base:{t.name}" for t in tool_knowledge_base()]
        + [f"mcp:{t.name}" for t in asyncio.run(mcp_server.list_tools())]
    )


def test_registered_tools_match_snapshot():
    expected = json.loads((FIXTURES / "registered_tools.json").read_text())
    assert _registered_tool_names() == expected


@pytest.mark.parametrize(("module", "attr"), RESOURCE_PATHS)
def test_module_relative_resources_exist(module, attr):
    path = _load(module, attr)
    assert path.exists(), f"{module}.{attr} -> {path} does not exist"


@pytest.mark.parametrize(("module", "attr"), RESOURCE_PARENT_DIRS)
def test_module_relative_resource_parent_dirs(module, attr):
    import src

    path = _load(module, attr)
    expected = Path(src.__file__).resolve().parent / "keys"
    assert path.parent.resolve() == expected, (
        f"{module}.{attr} -> {path.parent}, expected {expected}"
    )


LAYER_SUFFIXES = ("handler", "service", "schema", "entity", "extension", "task")


def test_layer_file_naming():
    internal = REPO_ROOT / "src" / "internal"
    bad = []
    for layer in LAYER_SUFFIXES:
        assert (internal / layer).is_dir(), f"layer directory missing: {layer}"
        for path in sorted((internal / layer).glob("*.py")):
            if path.name != "__init__.py" and not path.name.endswith(f"_{layer}.py"):
                bad.append(str(path.relative_to(REPO_ROOT)))
    assert not bad, f"files not named <topic>_<layer>.py: {bad}"
