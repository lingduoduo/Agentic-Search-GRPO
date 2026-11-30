"""The bundled retrieval servers honour the access_acl they are sent.

Defense in depth. The web layer enforces regardless, because a third-party
backend is free to ignore the field — but the servers we ship should not.
"""

from __future__ import annotations

import sys
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.app.http import retrieval_hybrid as hybrid
from src.app.http.retrieval_demo import create_app, parse_args
from src.internal.core.retrievers.tfidf import TfidfRetriever

DOCS = [
    {
        "id": "open",
        "title": "Zebra Handbook",
        "contents": "zebra migration",
        "metadata": {"acl": ["public"]},
    },
    {
        "id": "theirs",
        "title": "Zebra Handbook",
        "contents": "zebra migration secrets",
        "metadata": {"acl": ["user:someone_else"]},
    },
    {"id": "undeclared", "title": "Zebra Notes", "contents": "zebra migration notes"},
]


def _client():
    return TestClient(create_app(TfidfRetriever.from_docs(list(DOCS))))


def _ids(payload):
    rows = payload["results"]
    row = rows[0] if rows and isinstance(rows[0], list) else rows
    return {d.get("id") for d in row}


def test_documents_outside_the_acl_are_withheld():
    r = _client().post(
        "/retrieve",
        json={
            "queries": ["zebra migration"],
            "topk": 5,
            "filters": {"access_acl": ["public"]},
        },
    )
    assert r.status_code == 200
    ids = _ids(r.json())
    assert "theirs" not in ids
    assert "open" in ids


def test_documents_with_no_declared_acl_stay_public():
    r = _client().post(
        "/retrieve",
        json={
            "queries": ["zebra migration"],
            "topk": 5,
            "filters": {"access_acl": ["public"]},
        },
    )
    assert "undeclared" in _ids(r.json())


def test_no_filters_returns_everything():
    r = _client().post("/retrieve", json={"queries": ["zebra migration"], "topk": 5})
    assert {"open", "theirs", "undeclared"} <= _ids(r.json())


def test_the_matching_user_sees_their_own_document():
    r = _client().post(
        "/retrieve",
        json={
            "queries": ["zebra migration"],
            "topk": 5,
            "filters": {"access_acl": ["public", "user:someone_else"]},
        },
    )
    assert "theirs" in _ids(r.json())


def test_ignore_acl_serves_restricted_documents_anyway():
    """The opt-out that lets a client's own enforcement be tested in isolation.

    ``examples/verify_identity_capabilities.sh`` exists to prove the *web layer*
    withholds documents. Once this server enforces too, a passing run no longer
    distinguishes the two layers — the script starts the server with this flag
    so the only thing left standing between the corpus and the caller is the
    web layer.
    """
    app = create_app(TfidfRetriever.from_docs(list(DOCS)), ignore_acl=True)
    r = TestClient(app).post(
        "/retrieve",
        json={
            "queries": ["zebra migration"],
            "topk": 5,
            "filters": {"access_acl": ["public"]},
        },
    )
    assert r.status_code == 200
    assert "theirs" in _ids(r.json())


def test_ignore_acl_is_reachable_from_the_command_line():
    """Wiring, not behaviour: the script passes ``--ignore-acl`` to the CLI."""
    argv = ["--corpus_path", "corpus.jsonl", "--ignore-acl"]
    with patch.object(sys, "argv", ["demo", *argv]):
        assert parse_args().ignore_acl is True
    with patch.object(sys, "argv", ["demo", "--corpus_path", "corpus.jsonl"]):
        assert parse_args().ignore_acl is False


def _hybrid_client():
    # dense=None (sparse-only) so this doesn't need the e5 model download.
    app = hybrid.create_app(dense=None, sparse=TfidfRetriever.from_docs(list(DOCS)))
    return TestClient(app)


def test_hybrid_server_also_withholds_documents_outside_the_acl():
    r = _hybrid_client().post(
        "/retrieve",
        json={
            "queries": ["zebra migration"],
            "topk": 5,
            "filters": {"access_acl": ["public"]},
        },
    )
    assert r.status_code == 200
    ids = _ids(r.json())
    assert "theirs" not in ids
    assert "open" in ids
    assert "undeclared" in ids
