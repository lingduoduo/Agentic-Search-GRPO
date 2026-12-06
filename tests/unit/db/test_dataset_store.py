"""Managed knowledge-base datasets and documents in the SQLite store."""

from __future__ import annotations

import sqlite3

import pytest

from src.internal.service.store_service import AgenticSearchStore


@pytest.fixture
def store():
    with AgenticSearchStore(":memory:") as s:
        yield s


def _docs(*titles):
    return [
        {"id": f"d{i}", "title": t, "contents": f"About {t}", "metadata": {"acl": []}}
        for i, t in enumerate(titles, start=1)
    ]


def test_creates_lists_and_updates_a_dataset(store):
    created = store.create_dataset("kb", description="Docs", source="KB")

    assert created.name == "kb"
    assert created.description == "Docs"
    assert created.domain is None
    assert [d.name for d in store.list_datasets()] == ["kb"]

    assert store.update_dataset(created.id, domain="ml", description="New")
    updated = store.get_dataset_by_name("kb")
    assert (updated.description, updated.domain, updated.source) == ("New", "ml", "KB")
    assert updated.updated_at >= created.updated_at


def test_a_dataset_name_is_unique(store):
    store.create_dataset("kb")

    with pytest.raises(sqlite3.IntegrityError):
        store.create_dataset("kb")


def test_appends_documents_in_order_and_pages_them(store):
    ds = store.create_dataset("kb")
    store.add_dataset_documents(ds.id, _docs("Alpha", "Beta"))
    store.add_dataset_documents(ds.id, [{"id": 7, "text": "plain text field"}])

    page, total = store.list_dataset_documents(ds.id, offset=1, limit=2)

    assert total == 3
    assert [(d.position, d.title) for d in page] == [(1, "Beta"), (2, None)]
    assert page[1].doc_id == "7"
    assert page[1].contents == "plain text field"
    assert store.dataset_document_stats(ds.id)[0] == 3


def test_searches_titles_and_contents_ignoring_case(store):
    ds = store.create_dataset("kb")
    store.add_dataset_documents(ds.id, _docs("Alpha", "Beta%"))

    by_title, _ = store.list_dataset_documents(ds.id, search_word=" ALPHA ")
    by_contents, total = store.list_dataset_documents(ds.id, search_word="about beta%")

    assert [d.title for d in by_title] == ["Alpha"]
    assert [d.title for d in by_contents] == ["Beta%"]  # % is literal, not LIKE
    assert total == 1


def test_renames_disables_and_deletes_a_document(store):
    ds = store.create_dataset("kb")
    store.add_dataset_documents(ds.id, _docs("Alpha", "Beta"))
    alpha, beta = store.list_dataset_documents(ds.id)[0]

    assert store.update_dataset_document(ds.id, alpha.id, title="Renamed")
    assert store.update_dataset_document(ds.id, beta.id, enabled=False)
    assert store.get_dataset_document(ds.id, alpha.id).title == "Renamed"
    assert [d.title for d in store.enabled_dataset_documents(ds.id)] == ["Renamed"]

    assert store.delete_dataset_document(ds.id, alpha.id)
    assert store.enabled_dataset_documents(ds.id) == []
    assert not store.delete_dataset_document(ds.id, alpha.id)


def test_document_calls_are_scoped_to_their_dataset(store):
    first = store.create_dataset("a")
    second = store.create_dataset("b")
    store.add_dataset_documents(first.id, _docs("Alpha"))
    [doc], _ = store.list_dataset_documents(first.id)

    assert store.get_dataset_document(second.id, doc.id) is None
    assert not store.update_dataset_document(second.id, doc.id, enabled=False)
    assert not store.delete_dataset_document(second.id, doc.id)


def test_deleting_a_dataset_deletes_its_documents(store):
    ds = store.create_dataset("kb")
    store.add_dataset_documents(ds.id, _docs("Alpha"))

    assert store.delete_dataset(ds.id)

    assert store.get_dataset_by_name("kb") is None
    assert store.dataset_document_stats(ds.id) == (0, 0, 0)


def test_counts_documents_characters_and_hits(store):
    ds = store.create_dataset("kb")
    alpha, beta = store.add_dataset_documents(ds.id, _docs("Alpha", "Beta"))
    assert store.dataset_document_stats(ds.id) == (
        2,
        len("About Alpha") + len("About Beta"),
        0,
    )

    store.add_dataset_document_hits(ds.id, [alpha, beta])
    store.add_dataset_document_hits(ds.id, [alpha])

    assert store.get_dataset_document(ds.id, alpha).hit_count == 2
    assert store.get_dataset_document(ds.id, beta).hit_count == 1
    assert store.dataset_document_stats(ds.id)[2] == 3
    # A hit is not an edit.
    assert store.get_dataset_document(ds.id, alpha).updated_at == (
        store.get_dataset_document(ds.id, alpha).created_at
    )


def test_deletes_the_documents_named(store):
    ds = store.create_dataset("kb")
    alpha, beta, gamma = store.add_dataset_documents(
        ds.id, _docs("Alpha", "Beta", "Gamma")
    )

    store.delete_dataset_documents(ds.id, [alpha, gamma])

    page, total = store.list_dataset_documents(ds.id)
    assert (total, [d.id for d in page]) == (1, [beta])


def test_tracks_an_upload_batch_per_file(store):
    ds = store.create_dataset("kb")

    waiting = store.create_dataset_upload_batch(ds.id, [("a.txt", 12), ("b.jsonl", 40)])

    assert [(u.filename, u.size, u.status, u.position) for u in waiting] == [
        ("a.txt", 12, "waiting", 0),
        ("b.jsonl", 40, "waiting", 1),
    ]
    assert waiting[0].processing_started_at is None
    batch = waiting[0].batch
    assert waiting[1].batch == batch
    store.update_dataset_upload(
        waiting[0].id, status="parsing", stamp=["processing_started_at"]
    )
    store.update_dataset_upload(
        waiting[0].id,
        status="completed",
        document_count=3,
        segment_count=3,
        completed_segment_count=3,
        stamp=["indexing_completed_at", "completed_at"],
    )
    store.update_dataset_upload(waiting[1].id, status="error", error="Line 2: bad")
    done = store.list_dataset_upload_batch(ds.id, batch)
    assert [(u.status, u.document_count, u.error) for u in done] == [
        ("completed", 3, None),
        ("error", 0, "Line 2: bad"),
    ]
    first = done[0]
    assert (first.segment_count, first.completed_segment_count) == (3, 3)
    assert first.processing_started_at <= first.completed_at
    assert first.indexing_completed_at == first.completed_at
    assert first.parsing_completed_at is None
    assert done[1].completed_at is None
    assert (
        store.list_dataset_upload_batch(store.create_dataset("other").id, batch) == []
    )


def test_an_upload_update_only_sets_upload_fields(store):
    ds = store.create_dataset("kb")
    [upload] = store.create_dataset_upload_batch(ds.id, [("a.txt", 1)])

    with pytest.raises(ValueError, match="dataset_id"):
        store.update_dataset_upload(upload.id, dataset_id="elsewhere")
    with pytest.raises(ValueError, match="created_at"):
        store.update_dataset_upload(upload.id, stamp=["created_at"])


def test_records_search_test_queries_newest_first_per_dataset(store):
    store.add_dataset_query("kb", "first", top_k=5, result_count=2)
    store.add_dataset_query("other", "elsewhere", top_k=5, result_count=0)
    second = store.add_dataset_query("kb", "second", top_k=3, result_count=1)

    recent = store.list_dataset_queries("kb")

    assert [q.query for q in recent] == ["second", "first"]
    assert (recent[0].top_k, recent[0].result_count) == (3, 1)
    assert recent[0].created_at == second.created_at
    assert [q.query for q in store.list_dataset_queries("kb", limit=1)] == ["second"]
