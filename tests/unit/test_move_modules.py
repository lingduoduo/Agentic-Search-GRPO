"""Tests for bin/move_modules.py, the layout-move codemod."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "bin" / "move_modules.py"
spec = importlib.util.spec_from_file_location("move_modules", SCRIPT)
move_modules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(move_modules)
rewrite = move_modules.rewrite

M = [
    ("src.zz_fixture.alpha", "src.zz_fixture.beta"),
    (
        "src.zz_fixture.alpha.leaf",
        "src.zz_fixture.beta.moved_leaf",
    ),
]


def test_longest_prefix_wins():
    assert (
        rewrite("from src.zz_fixture.alpha.leaf import X", M)
        == "from src.zz_fixture.beta.moved_leaf import X"
    )


def test_word_boundary():
    assert rewrite("src.zz_fixture.alpha_utils", M) == "src.zz_fixture.alpha_utils"


def test_slash_form():
    assert (
        rewrite("see src/zz_fixture/alpha/utils.py", M)
        == "see src/zz_fixture/beta/utils.py"
    )


def test_slash_form_word_boundary():
    m = [("src.zz_fixture.search", "src.zz_fixture.gamma.search")]
    assert rewrite("src/zz_fixture/search_x/a.py", m) == "src/zz_fixture/search_x/a.py"
    assert (
        rewrite("src/zz_fixture/search/a.py", m) == "src/zz_fixture/gamma/search/a.py"
    )
    assert rewrite("src/zz_fixture/search.py", m) == "src/zz_fixture/gamma/search.py"


def test_patch_string():
    assert (
        rewrite('patch("src.zz_fixture.alpha.utils.f")', M)
        == 'patch("src.zz_fixture.beta.utils.f")'
    )


def test_not_rewritten_inside_longer_dotted_path():
    assert rewrite("other.src.zz_fixture.alpha.x", M) == "other.src.zz_fixture.alpha.x"


def test_slash_form_after_dot_slash_prefix():
    assert rewrite("./src/zz_fixture/alpha/a.py", M) == "./src/zz_fixture/beta/a.py"


# --- CLI, exercised against a throwaway repo ------------------------------


def _vcs(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _vcs(root, "init", "-q")
    _vcs(root, "config", "user.email", "t@example.com")
    _vcs(root, "config", "user.name", "t")
    _write(root, "src/__init__.py", "")
    _write(root, "src/old/__init__.py", "")
    _write(root, "src/old/mod.py", "X = 1\n")
    _write(root, "src/old/inner.py", "Y = 1\n")
    _write(root, "src/single.py", "Z = 1\n")
    _write(root, "src/user.py", "from src.old.mod import X\nimport src.single\n")
    _write(root, "docs/superpowers/plan.md", "src.old stays\n")
    _write(root, "docs/guide.md", "see src/old/mod.py\n")
    _write(root, "tests/fixtures/layout/retired_roots.txt", "src.old\n")
    _vcs(root, "add", "-A")
    _vcs(root, "commit", "-qm", "init")
    return root


def _run(repo: Path, mapping: str, *flags: str):
    mapfile = repo.parent / "moves.map"
    mapfile.write_text(mapping)
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(mapfile), *flags],
        cwd=repo,
        capture_output=True,
        text=True,
    )


def test_cli_moves_package_and_module_and_rewrites(repo: Path):
    result = _run(
        repo,
        "# comment\nsrc.old -> src.new.pkg\nsrc.single -> src.new.single_mod\n",
    )
    assert result.returncode == 0, result.stderr
    assert (repo / "src/new/pkg/mod.py").read_text() == "X = 1\n"
    assert (repo / "src/new/single_mod.py").exists()
    assert not (repo / "src/old").exists()
    assert "src/new/__init__.py" in _vcs(repo, "ls-files")
    assert (repo / "src/user.py").read_text() == (
        "from src.new.pkg.mod import X\nimport src.new.single_mod\n"
    )
    assert (repo / "docs/guide.md").read_text() == "see src/new/pkg/mod.py\n"


def test_cli_leaves_plans_and_retired_roots_alone(repo: Path):
    assert _run(repo, "src.old -> src.new\n").returncode == 0
    assert (repo / "docs/superpowers/plan.md").read_text() == "src.old stays\n"
    assert (repo / "tests/fixtures/layout/retired_roots.txt").read_text() == (
        "src.old\n"
    )


def test_cli_nested_entries_move_with_parent(repo: Path):
    result = _run(repo, "src.old -> src.new\nsrc.old.inner -> src.new.renamed\n")
    assert result.returncode == 0, result.stderr
    assert (repo / "src/new/mod.py").exists()
    assert (repo / "src/new/renamed.py").exists()
    assert not (repo / "src/new/inner.py").exists()


def test_cli_dry_run_changes_nothing(repo: Path):
    result = _run(repo, "src.old -> src.new\n", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "src/old -> src/new" in result.stdout
    assert "src/user.py: 1" in result.stdout
    assert (repo / "src/old/mod.py").exists()
    assert not (repo / "src/new").exists()
    assert "src.old" in (repo / "src/user.py").read_text()
    assert _vcs(repo, "status", "--porcelain") == ""


def test_cli_fails_when_source_missing(repo: Path):
    result = _run(repo, "src.nope -> src.new\n")
    assert result.returncode != 0
    assert "source does not exist" in result.stderr


def test_cli_fails_when_target_exists(repo: Path):
    result = _run(repo, "src.old -> src.single\n")
    assert result.returncode != 0
    assert "target already exists" in result.stderr
    assert (repo / "src/old/mod.py").exists()


def test_cli_preserves_crlf_line_endings(repo: Path):
    crlf = repo / "docs" / "crlf.md"
    crlf.write_bytes(b"see src/old/mod.py\r\nsecond line\r\n")
    _vcs(repo, "add", "-A")
    _vcs(repo, "commit", "-qm", "crlf")
    assert _run(repo, "src.old -> src.new\n").returncode == 0
    assert crlf.read_bytes() == b"see src/new/mod.py\r\nsecond line\r\n"
