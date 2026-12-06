"""Managing datasets through /api/datasets: the store, the exported corpus
file, the manifest entry, and the in-process index rebuild."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config import load_app_settings
from src.internal.service.store_service import AgenticSearchStore
from src.app.http import retrieval_demo as demo
from src.internal.service import corpus_registry_service as corpus_registry
from src.internal.handler import datasets_handler as datasets_api
from src.app.http.web_app import SearchExperienceSettings, create_web_app

LEGACY_DOCS = [
    {
        "id": "doc_001",
        "title": "Dense Retrieval",
        "contents": "Vectors.",
        "metadata": {"acl": ["public"], "source": "Vector Docs"},
    },
    {"id": "doc_002", "title": "BM25", "contents": "Sparse ranking."},
]


def _read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A manifest with one registered corpus ('legacy') and one whose file is
    gone ('gone'); managed datasets export under tmp_path/datasets."""
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text("".join(json.dumps(d) + "\n" for d in LEGACY_DOCS))
    manifest = tmp_path / "corpora.json"
    manifest.write_text(
        json.dumps(
            {
                "legacy": {
                    "path": str(legacy),
                    "docs": 2,
                    "domain": "ml",
                    "source": "Legacy KB",
                },
                "gone": {"path": str(tmp_path / "gone.jsonl"), "docs": 1},
            }
        )
    )
    monkeypatch.setattr(corpus_registry, "DEFAULT_MANIFEST_PATH", str(manifest))
    monkeypatch.setattr(datasets_api, "DATASETS_DIR", str(tmp_path / "datasets"))
    return {
        "manifest": manifest,
        "legacy": legacy,
        "export": lambda name: tmp_path / "datasets" / f"{name}.jsonl",
    }


def _manifest(files):
    return json.loads(files["manifest"].read_text())


def _client(monkeypatch, env=None):
    monkeypatch.setenv("AGENTIC_SEARCH_DEV_ADMIN", "false")
    return TestClient(
        create_web_app(
            SearchExperienceSettings(
                db_path=":memory:", search_url="http://localhost:8001/retrieve"
            ),
            app_settings=load_app_settings(env or {}),
            store=AgenticSearchStore(":memory:"),
        )
    )


def _sign_in(client, email):
    credentials = {"email": email, "password": "test-only-password"}
    client.post("/auth/register", json=credentials)
    client.post(
        "/auth/login",
        data={"username": credentials["email"], "password": credentials["password"]},
    )


@pytest.fixture
def admin(monkeypatch, files):
    client = _client(monkeypatch)
    _sign_in(client, "admin@example.test")  # the first account is the admin
    return client


def _documents(client, name):
    return client.get(f"/api/datasets/{name}/documents").json()["list"]


# --- datasets --------------------------------------------------------------


def test_creates_a_dataset_and_registers_its_empty_corpus(admin, files):
    response = admin.post(
        "/api/datasets",
        json={"name": "kb", "description": " Team docs ", "source": "Team KB"},
    )

    assert response.status_code == 201
    created = response.json()
    assert created["managed"] is True
    assert created["description"] == "Team docs"
    assert created["source"] == "Team KB"
    assert created["docs"] == 0
    assert created["available"] is True
    assert created["updated_at"]
    assert _manifest(files)["kb"] == {
        "path": str(files["export"]("kb")),
        "docs": 0,
        "domain": None,
        "source": "Team KB",
    }
    assert _read(files["export"]("kb")) == []
    names = [d["name"] for d in admin.get("/api/datasets").json()["list"]]
    assert names == ["gone", "kb", "legacy"]


@pytest.mark.parametrize("name", ["", "Has Caps", "a,b", "../up", "-lead", "x" * 65])
def test_rejects_a_name_that_cannot_be_a_corpus_key(admin, name):
    assert admin.post("/api/datasets", json={"name": name}).status_code == 422


def test_rejects_a_taken_name(admin):
    assert admin.post("/api/datasets", json={"name": "legacy"}).status_code == 409
    assert admin.post("/api/datasets", json={"name": "kb"}).status_code == 201
    taken = admin.post("/api/datasets", json={"name": "kb"})
    assert taken.status_code == 409
    assert taken.json()["detail"] == "That name is taken."


def test_updates_only_the_fields_sent(admin, files):
    admin.post(
        "/api/datasets",
        json={"name": "kb", "description": "Docs", "domain": "ml", "source": "KB"},
    )

    response = admin.patch("/api/datasets/kb", json={"domain": "nlp", "source": " "})

    assert response.status_code == 200
    updated = response.json()
    assert updated["description"] == "Docs"
    assert updated["domain"] == "nlp"
    assert updated["source"] == "kb"  # cleared: falls back to the name
    assert _manifest(files)["kb"]["domain"] == "nlp"
    assert _manifest(files)["kb"]["source"] == "kb"


def test_an_unmanaged_corpus_must_be_imported_before_it_changes(admin):
    for response in (
        admin.patch("/api/datasets/legacy", json={"description": "x"}),
        admin.delete("/api/datasets/legacy"),
    ):
        assert response.status_code == 409
        assert response.json()["detail"] == "Import this dataset before changing it."
    assert admin.patch("/api/datasets/nope", json={}).status_code == 404
    assert admin.delete("/api/datasets/nope").status_code == 404


def test_deletes_a_created_dataset_and_its_corpus(admin, files):
    admin.post("/api/datasets", json={"name": "kb"})

    assert admin.delete("/api/datasets/kb").status_code == 204

    assert "kb" not in _manifest(files)
    assert not files["export"]("kb").exists()
    assert admin.get("/api/datasets/kb").status_code == 404


# --- import ----------------------------------------------------------------


def test_imports_a_registered_corpus(admin, files):
    response = admin.post("/api/datasets/legacy/import")

    assert response.status_code == 200
    imported = response.json()
    assert imported["managed"] is True
    assert imported["docs"] == 2
    assert imported["source"] == "Legacy KB"
    assert imported["domain"] == "ml"
    assert imported["path"] == str(files["export"]("legacy"))
    assert _manifest(files)["legacy"]["path"] == str(files["export"]("legacy"))
    # Exported as stored; a document without metadata gets an empty one.
    assert _read(files["export"]("legacy")) == [
        LEGACY_DOCS[0],
        {**LEGACY_DOCS[1], "metadata": {}},
    ]
    assert _read(files["legacy"]) == LEGACY_DOCS  # the original is untouched
    docs = _documents(admin, "legacy")
    assert [d["id"] for d in docs] == ["doc_001", "doc_002"]
    assert all(d["document_id"] and d["enabled"] for d in docs)
    assert docs[1]["source"] == "Legacy KB"  # no source of its own


def test_import_refuses_a_managed_or_missing_corpus(admin):
    admin.post("/api/datasets/legacy/import")

    assert admin.post("/api/datasets/legacy/import").status_code == 409
    gone = admin.post("/api/datasets/gone/import")
    assert gone.status_code == 409
    assert gone.json()["detail"] == "The dataset's file is missing on the server."
    assert admin.post("/api/datasets/nope/import").status_code == 404


def test_deleting_an_imported_dataset_registers_its_original_again(admin, files):
    admin.post("/api/datasets/legacy/import")

    assert admin.delete("/api/datasets/legacy").status_code == 204

    restored = admin.get("/api/datasets/legacy").json()
    assert restored["managed"] is False
    assert restored["path"] == str(files["legacy"])
    assert restored["docs"] == 2
    assert not files["export"]("legacy").exists()


# --- documents -------------------------------------------------------------


def test_renames_disables_and_deletes_documents(admin, files):
    admin.post("/api/datasets/legacy/import")
    first, second = _documents(admin, "legacy")
    url = "/api/datasets/legacy/documents/{}".format

    renamed = admin.patch(url(first["document_id"]), json={"title": " Dense "})
    disabled = admin.patch(url(second["document_id"]), json={"enabled": False})

    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Dense"
    assert disabled.json()["enabled"] is False
    assert admin.get(url(second["document_id"])).json()["enabled"] is False
    # Search gets only the enabled documents, as renamed.
    [exported] = _read(files["export"]("legacy"))
    assert (exported["id"], exported["title"]) == ("doc_001", "Dense")
    assert _manifest(files)["legacy"]["docs"] == 1
    # The store keeps both.
    assert admin.get("/api/datasets/legacy").json()["docs"] == 2

    assert admin.delete(url(first["document_id"])).status_code == 204
    assert [d["id"] for d in _documents(admin, "legacy")] == ["doc_002"]
    assert _read(files["export"]("legacy")) == []


def test_document_routes_need_a_managed_dataset_and_a_real_document(admin):
    url = "/api/datasets/{}/documents/{}".format
    assert admin.get(url("legacy", "x")).status_code == 409
    admin.post("/api/datasets/legacy/import")

    assert admin.get(url("legacy", "x")).status_code == 404
    assert admin.patch(url("legacy", "x"), json={"enabled": False}).status_code == 404
    assert admin.delete(url("legacy", "x")).status_code == 404
    doc = _documents(admin, "legacy")[0]["document_id"]
    assert admin.patch(url("legacy", doc), json={"title": ""}).status_code == 422


def test_management_requires_an_admin(monkeypatch, files):
    client = _client(monkeypatch)
    _sign_in(client, "admin@example.test")
    client.post("/auth/logout")
    _sign_in(client, "user@example.test")

    assert client.post("/api/datasets", json={"name": "kb"}).status_code == 403
    assert client.post("/api/datasets/legacy/import").status_code == 403


# --- in-process retrieval --------------------------------------------------


def test_a_change_rebuilds_the_in_process_index_that_serves_it(monkeypatch, files):
    builds: list[list[str]] = []

    def from_docs(docs):
        builds.append([d["id"] for d in docs])
        return object()

    monkeypatch.setattr(demo.TfidfRetriever, "from_docs", from_docs)
    monkeypatch.setattr(demo, "create_app", lambda retriever: FastAPI())
    # Startup reads the same manifest the router writes.
    resolve = corpus_registry.resolve_corpus_docs
    monkeypatch.setattr(
        corpus_registry,
        "resolve_corpus_docs",
        lambda spec: resolve(spec, manifest=_manifest(files)),
    )
    client = _client(monkeypatch, {"AGENTIC_SEARCH_EMBEDDED_RETRIEVAL": "legacy"})
    _sign_in(client, "admin@example.test")
    assert builds == [["doc_001", "doc_002"]]

    client.post("/api/datasets/legacy/import")
    doc = _documents(client, "legacy")[1]["document_id"]
    client.patch(f"/api/datasets/legacy/documents/{doc}", json={"enabled": False})
    client.post("/api/datasets", json={"name": "other"})  # not served: no rebuild

    assert builds[-1] == ["doc_001"]
    assert len(builds) == 3  # startup, import, disable


def test_a_failed_rebuild_keeps_the_change(monkeypatch, files):
    monkeypatch.setattr(demo.TfidfRetriever, "from_docs", lambda docs: object())
    monkeypatch.setattr(demo, "create_app", lambda retriever: FastAPI())
    calls = {"n": 0}

    def resolve(spec):
        calls["n"] += 1
        if calls["n"] > 1:
            raise ValueError("empty vocabulary")
        return []

    monkeypatch.setattr(corpus_registry, "resolve_corpus_docs", resolve)
    client = _client(monkeypatch, {"AGENTIC_SEARCH_EMBEDDED_RETRIEVAL": "legacy"})
    _sign_in(client, "admin@example.test")

    assert client.post("/api/datasets/legacy/import").status_code == 200
    assert client.get("/api/datasets/legacy").json()["managed"] is True


# --- uploads ---------------------------------------------------------------


def _upload(client, name, *files):
    return client.post(
        f"/api/datasets/{name}/documents",
        files=[
            ("files", (filename, data, "application/octet-stream"))
            for filename, data in files
        ],
    )


def test_uploads_files_in_a_batch_and_publishes_them(admin, files):
    admin.post("/api/datasets", json={"name": "kb"})

    response = _upload(
        admin,
        "kb",
        ("notes.txt", b"Team notes about retrieval."),
        ("docs.jsonl", b'{"id": "d1", "title": "BM25", "contents": "Sparse."}\n'),
        ("broken.jsonl", b"{not json"),
    )

    assert response.status_code == 202
    accepted = response.json()
    assert [f["status"] for f in accepted["files"]] == ["waiting"] * 3
    assert accepted["done"] is False
    # The test client runs background tasks before returning, so it is done.
    batch = admin.get(f"/api/datasets/kb/documents/batch/{accepted['batch']}").json()
    assert batch["done"] is True
    assert [
        (f["filename"], f["status"], f["document_count"]) for f in batch["files"]
    ] == [
        ("notes.txt", "completed", 1),
        ("docs.jsonl", "completed", 1),
        ("broken.jsonl", "error", 0),
    ]
    assert batch["files"][2]["error"].startswith("Line 1: not valid JSON")
    assert [d["title"] for d in _documents(admin, "kb")] == ["notes", "BM25"]
    assert [d["id"] for d in _read(files["export"]("kb"))] == ["notes-1", "d1"]
    assert _manifest(files)["kb"]["docs"] == 2


def test_an_upload_reports_size_passages_and_stage_times(admin, monkeypatch):
    monkeypatch.setattr(datasets_api, "INDEX_BATCH", 2)  # several writes
    admin.post("/api/datasets", json={"name": "kb"})
    body = " ".join(f"word{i}" for i in range(700)).encode()

    accepted = _upload(admin, "kb", ("long.txt", body), ("bad.jsonl", b"{x")).json()

    assert [f["size"] for f in accepted["files"]] == [len(body), 2]
    assert accepted["files"][0]["processing_started_at"] is None
    batch = admin.get(f"/api/datasets/kb/documents/batch/{accepted['batch']}").json()
    done, failed = batch["files"]
    assert done["status"] == "completed"
    assert (done["segment_count"], done["completed_segment_count"]) == (3, 3)
    assert done["document_count"] == 3
    stages = [
        done[key]
        for key in (
            "processing_started_at",
            "parsing_completed_at",
            "splitting_completed_at",
            "indexing_completed_at",
            "completed_at",
        )
    ]
    assert None not in stages
    assert stages == sorted(stages)
    assert failed["status"] == "error"
    assert failed["processing_started_at"] is not None
    assert failed["parsing_completed_at"] is not None  # it was text; the lines failed
    assert failed["splitting_completed_at"] is None
    assert failed["completed_at"] is None


def test_a_file_that_fails_while_indexing_leaves_none_of_its_documents(
    admin, monkeypatch
):
    monkeypatch.setattr(datasets_api, "INDEX_BATCH", 1)
    admin.post("/api/datasets", json={"name": "kb"})
    original = AgenticSearchStore.add_dataset_documents
    calls = []

    def fail_on_second_write(self, dataset_id, documents):
        calls.append(len(documents))
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return original(self, dataset_id, documents)

    monkeypatch.setattr(
        AgenticSearchStore, "add_dataset_documents", fail_on_second_write
    )
    body = " ".join(f"word{i}" for i in range(700)).encode()

    accepted = _upload(admin, "kb", ("long.txt", body)).json()

    [file] = admin.get(f"/api/datasets/kb/documents/batch/{accepted['batch']}").json()[
        "files"
    ]
    assert (file["status"], file["error"]) == (
        "error",
        "The file could not be processed.",
    )
    assert file["completed_segment_count"] == 0
    assert _documents(admin, "kb") == []


def _custom(rule, *files, client):
    return client.post(
        "/api/datasets/kb/documents",
        files=[("files", (f, d, "text/plain")) for f, d in files],
        data={"process_type": "custom", "rule": json.dumps(rule)},
    )


def test_a_custom_rule_sets_passage_size_separators_and_clean_up(admin):
    admin.post("/api/datasets", json={"name": "kb"})
    paragraph = " ".join(f"w{i}" for i in range(60))
    text = (
        f"Mail   me at a@b.io or see https://x.test/page.\n\n\n\n{paragraph}\n\n"
        f"{paragraph}\n\n{paragraph}"
    )
    rule = {
        "pre_process_rule": [
            {"id": "remove_extra_space", "enabled": True},
            {"id": "remove_url_and_email", "enabled": True},
        ],
        "segment": {"separators": ["\n\n"], "chunk_size": 70, "chunk_overlap": 0},
    }

    response = _custom(rule, ("notes.txt", text.encode()), client=admin)

    assert response.status_code == 202
    # Cleaned, then split at blank lines: the short first line shares a
    # passage with the next paragraph, but two 60-word paragraphs never fit in 70.
    assert [d["contents"] for d in _documents(admin, "kb")] == [
        f"Mail me at or see\n\n{paragraph}",
        paragraph,
        paragraph,
    ]


def test_a_custom_rule_cuts_text_no_separator_breaks(admin):
    admin.post("/api/datasets", json={"name": "kb"})
    words = " ".join(f"w{i}" for i in range(120))
    rule = {"segment": {"separators": ["\n\n"], "chunk_size": 50, "chunk_overlap": 10}}

    _custom(rule, ("a.txt", words.encode()), client=admin)

    docs = _documents(admin, "kb")
    assert [len(d["contents"].split()) for d in docs] == [50, 50, 40]
    assert docs[1]["contents"].startswith("w40 ")  # 10 words carried over


def test_automatic_processing_ignores_a_rule(admin):
    admin.post("/api/datasets", json={"name": "kb"})

    response = admin.post(
        "/api/datasets/kb/documents",
        files=[("files", ("a.txt", b"Plain notes.", "text/plain"))],
        data={"process_type": "automatic", "rule": "not even json"},
    )

    assert response.status_code == 202
    assert [d["contents"] for d in _documents(admin, "kb")] == ["Plain notes."]


@pytest.mark.parametrize(
    ("data", "detail"),
    [
        ({"process_type": "custom"}, "Custom processing needs a rule."),
        ({"process_type": "custom", "rule": "{"}, "Invalid rule"),
        (
            {
                "process_type": "custom",
                "rule": json.dumps(
                    {
                        "segment": {
                            "separators": ["\n"],
                            "chunk_size": 100,
                            "chunk_overlap": 50,
                        }
                    }
                ),
            },
            "Invalid rule: segment: chunk_overlap must be under half of chunk_size.",
        ),
        (
            {
                "process_type": "custom",
                "rule": json.dumps(
                    {"segment": {"separators": [""], "chunk_size": 100}}
                ),
            },
            "Invalid rule: segment.separators: each separator must be 1-20 characters.",
        ),
        (
            {
                "process_type": "custom",
                "rule": json.dumps(
                    {
                        "pre_process_rule": [{"id": "shout", "enabled": True}],
                        "segment": {"separators": ["\n"], "chunk_size": 100},
                    }
                ),
            },
            "Invalid rule: pre_process_rule.0.id",
        ),
    ],
)
def test_a_custom_upload_needs_a_usable_rule(admin, data, detail):
    admin.post("/api/datasets", json={"name": "kb"})

    response = admin.post(
        "/api/datasets/kb/documents",
        files=[("files", ("a.txt", b"x", "text/plain"))],
        data=data,
    )

    assert response.status_code == 422
    assert response.json()["detail"].startswith(detail)
    assert _documents(admin, "kb") == []


def test_an_unknown_process_type_is_refused(admin):
    admin.post("/api/datasets", json={"name": "kb"})

    response = admin.post(
        "/api/datasets/kb/documents",
        files=[("files", ("a.txt", b"x", "text/plain"))],
        data={"process_type": "magic"},
    )

    assert response.status_code == 422


def test_upload_rejects_bad_requests_before_storing_anything(admin, monkeypatch):
    admin.post("/api/datasets", json={"name": "kb"})

    wrong_type = _upload(admin, "kb", ("a.txt", b"ok"), ("b.pdf", b"%PDF"))
    assert wrong_type.status_code == 422
    assert wrong_type.json()["detail"] == "b.pdf: use .jsonl, .txt or .md files."

    monkeypatch.setattr(datasets_api, "MAX_UPLOAD_BYTES", 4)
    too_big = _upload(admin, "kb", ("a.txt", b"12345"))
    assert too_big.status_code == 413

    monkeypatch.setattr(datasets_api, "MAX_UPLOAD_FILES", 1)
    too_many = _upload(admin, "kb", ("a.txt", b"1"), ("b.txt", b"2"))
    assert too_many.status_code == 422

    assert _documents(admin, "kb") == []


def test_upload_needs_a_managed_dataset(admin):
    assert _upload(admin, "legacy", ("a.txt", b"x")).status_code == 409
    assert _upload(admin, "nope", ("a.txt", b"x")).status_code == 404


def test_an_unknown_batch_is_not_found(admin):
    admin.post("/api/datasets", json={"name": "kb"})

    missing = admin.get("/api/datasets/kb/documents/batch/batch_nope")

    assert missing.status_code == 404
    assert missing.json()["detail"] == "Upload batch not found."


def test_a_batch_belongs_to_its_dataset(admin):
    admin.post("/api/datasets", json={"name": "a"})
    admin.post("/api/datasets", json={"name": "b"})
    batch = _upload(admin, "a", ("x.txt", b"x")).json()["batch"]

    assert admin.get(f"/api/datasets/b/documents/batch/{batch}").status_code == 404


def test_a_failed_upload_changes_nothing_in_search(admin, files):
    admin.post("/api/datasets", json={"name": "kb"})
    before = files["export"]("kb").stat().st_mtime_ns

    _upload(admin, "kb", ("broken.jsonl", b"{not json"))

    assert files["export"]("kb").stat().st_mtime_ns == before


# --- search test and recent queries ----------------------------------------


def test_searches_an_unmanaged_corpus_and_logs_the_query(admin):
    response = admin.post(
        "/api/datasets/legacy/hit", json={"query": " sparse ranking ", "top_k": 3}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "sparse ranking"
    assert body["top_k"] == 3
    assert body["latency_ms"] >= 0
    [top] = body["results"]  # the other document shares no terms
    assert top["id"] == "doc_002"
    assert top["title"] == "BM25"
    assert top["contents"] == "Sparse ranking."
    assert top["source"] == "Legacy KB"  # the corpus label, as at search time
    assert 0 < top["score"] <= 1
    assert top["keywords"] == ["sparse", "ranking"]
    assert (top["position"], top["character_count"]) == (1, len("Sparse ranking."))
    # Unmanaged: nothing in the store to point at or count.
    assert (top["document_id"], top["hit_count"], top["filename"]) == (None, None, None)
    recent = admin.get("/api/datasets/legacy/queries").json()
    assert [(q["query"], q["top_k"], q["result_count"]) for q in recent] == [
        ("sparse ranking", 3, 1)
    ]


def test_a_managed_dataset_is_searched_without_its_disabled_documents(admin):
    admin.post("/api/datasets/legacy/import")
    vectors = _documents(admin, "legacy")[0]["document_id"]
    admin.patch(f"/api/datasets/legacy/documents/{vectors}", json={"enabled": False})

    hits = admin.post("/api/datasets/legacy/hit", json={"query": "vectors"}).json()

    assert hits["results"] == []
    ranking = admin.post("/api/datasets/legacy/hit", json={"query": "ranking"})
    assert [r["id"] for r in ranking.json()["results"]] == ["doc_002"]


def test_a_search_test_counts_hits_and_explains_each_result(admin):
    admin.post("/api/datasets", json={"name": "kb"})
    _upload(
        admin,
        "kb",
        ("guide.md", b"# Guide\n\nDense retrieval with vectors."),
        ("other.txt", b"Sparse lexical ranking."),
    )

    first = admin.post("/api/datasets/kb/hit", json={"query": "the dense vectors"})
    [top] = first.json()["results"]

    guide = _documents(admin, "kb")[0]
    assert top["document_id"] == guide["document_id"]
    assert top["position"] == guide["position"] == 0
    assert top["filename"] == "guide.md"
    assert top["keywords"] == ["dense", "vectors"]  # "the" is a stop word
    assert top["character_count"] == len("Dense retrieval with vectors.")
    assert top["hit_count"] == 1
    again = admin.post("/api/datasets/kb/hit", json={"query": "retrieval"}).json()
    assert again["results"][0]["hit_count"] == 2
    assert _documents(admin, "kb")[0]["hit_count"] == 2
    assert _documents(admin, "kb")[1]["hit_count"] == 0
    dataset = admin.get("/api/datasets/kb").json()
    assert dataset["hit_count"] == 2
    assert dataset["character_count"] == len("Dense retrieval with vectors.") + len(
        "Sparse lexical ranking."
    )


def test_recent_queries_are_newest_first(admin):
    for query in ("first", "second"):
        admin.post("/api/datasets/legacy/hit", json={"query": query})

    recent = admin.get("/api/datasets/legacy/queries").json()

    assert [q["query"] for q in recent] == ["second", "first"]
    assert all(q["result_count"] == 0 for q in recent)


def test_hit_refuses_what_cannot_be_searched(admin):
    admin.post("/api/datasets", json={"name": "kb"})

    empty = admin.post("/api/datasets/kb/hit", json={"query": "x"})
    assert empty.status_code == 409
    assert empty.json()["detail"] == "This dataset has no enabled documents."
    gone = admin.post("/api/datasets/gone/hit", json={"query": "x"})
    assert gone.status_code == 409
    assert admin.post("/api/datasets/nope/hit", json={"query": "x"}).status_code == 404
    assert (
        admin.post("/api/datasets/legacy/hit", json={"query": "  "}).status_code == 422
    )
    assert admin.post("/api/datasets/legacy/hit", json={"query": ""}).status_code == 422
    too_many = admin.post("/api/datasets/legacy/hit", json={"query": "x", "top_k": 21})
    assert too_many.status_code == 422
    assert admin.get("/api/datasets/nope/queries").status_code == 404
    assert admin.get("/api/datasets/kb/queries").json() == []


def test_a_dataset_of_stop_words_cannot_be_searched(admin):
    admin.post("/api/datasets", json={"name": "kb"})
    _upload(admin, "kb", ("a.jsonl", b'{"contents": "the and of"}\n'))

    response = admin.post("/api/datasets/kb/hit", json={"query": "the"})

    assert response.status_code == 409
    assert response.json()["detail"] == "Nothing in this dataset can be searched."
