import numpy as np

import src.pkg.utils.embedding_gate as embedding_gate
from src.internal.core.rag.models import ContextDocument
from src.internal.service.web_search_flow_service import _direct_gate_decision
from src.pkg.utils.embedding_gate import (
    gate_embedder,
    make_cosine_fn,
    search_direct_cos_min,
)
from src.pkg.utils.text_processing import levenshtein_lt2, normalize_for_match


def test_norm_lowercases_strips_and_collapses():
    assert normalize_for_match("  FAISS? ") == "faiss"
    assert normalize_for_match("Dense   Retrieval") == "dense retrieval"


def test_levenshtein_lt2_true_for_zero_and_one_edit():
    assert levenshtein_lt2("faiss", "faiss") is True  # distance 0
    assert levenshtein_lt2("faiss", "faisz") is True  # 1 substitution
    assert levenshtein_lt2("faiss", "faisss") is True  # 1 insertion
    assert levenshtein_lt2("faisss", "faiss") is True  # 1 deletion


def test_levenshtein_lt2_false_for_two_or_more_edits():
    assert levenshtein_lt2("cat", "dog") is False
    assert levenshtein_lt2("faiss", "hnsw") is False
    assert levenshtein_lt2("faiss", "fabss") is True  # exactly 1 sub → still True
    assert levenshtein_lt2("faiss", "fabsz") is False  # 2 subs


def _d(title, *, score=0.5, content="body", i=1):
    return ContextDocument(
        id=f"D{i}", title=title, content=content, url=None, score=score
    )


def test_exact_title_routes_direct_without_touching_embedder():
    calls = {"n": 0}

    def cos(q, p):
        calls["n"] += 1
        return 0.0

    strong, tier, top, cosine = _direct_gate_decision(
        "FAISS", [_d("faiss"), _d("other", score=0.1, i=2)], cos_min=0.8, cosine_fn=cos
    )
    assert (strong, tier) == (True, "exact")
    assert calls["n"] == 0  # exact match short-circuits before any embed
    assert cosine is None
    assert top == 0.5


def test_fuzzy_typo_with_high_cosine_routes_direct():
    strong, tier, _top, cosine = _direct_gate_decision(
        "faisz", [_d("faiss")], cos_min=0.8, cosine_fn=lambda q, p: 0.95
    )
    assert (strong, tier) == (True, "fuzzy")
    assert cosine == 0.95


def test_fuzzy_near_match_with_low_cosine_escalates():
    # "car" vs "cat": edit distance 1 but unrelated → semantic verify fails.
    strong, tier, _top, _cos = _direct_gate_decision(
        "car", [_d("cat")], cos_min=0.8, cosine_fn=lambda q, p: 0.1
    )
    assert (strong, tier) == (False, "weak")


def test_semantic_equivalent_phrasing_routes_direct():
    strong, tier, _top, cosine = _direct_gate_decision(
        "vector index library", [_d("faiss")], cos_min=0.8, cosine_fn=lambda q, p: 0.9
    )
    assert (strong, tier) == (True, "semantic")
    assert cosine == 0.9


def test_semantic_low_cosine_escalates():
    strong, tier, _top, _cos = _direct_gate_decision(
        "weather today", [_d("faiss")], cos_min=0.8, cosine_fn=lambda q, p: 0.2
    )
    assert (strong, tier) == (False, "weak")


def test_no_embedder_semantic_path_escalates():
    strong, tier, _top, cosine = _direct_gate_decision(
        "vector index", [_d("faiss")], cos_min=0.8, cosine_fn=lambda q, p: None
    )
    assert (strong, tier) == (False, "weak")
    assert cosine is None


def test_empty_docs_escalate():
    strong, tier, top, cosine = _direct_gate_decision(
        "faiss", [], cos_min=0.8, cosine_fn=lambda q, p: 0.9
    )
    assert (strong, tier, top, cosine) == (False, "weak", 0.0, None)


def test_cos_min_default_and_override(monkeypatch):
    monkeypatch.delenv("AGENTIC_SEARCH_SEARCH_DIRECT_COS_MIN", raising=False)
    assert search_direct_cos_min() == 0.8
    monkeypatch.setenv("AGENTIC_SEARCH_SEARCH_DIRECT_COS_MIN", "0.7")
    assert search_direct_cos_min() == 0.7


def test_make_cosine_fn_none_embedder_returns_none():
    assert make_cosine_fn(None)("a", "b") is None


def test_make_cosine_fn_identical_vectors_cosine_one():
    emb = lambda texts: np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)  # noqa: E731
    assert abs(make_cosine_fn(emb)("x", "y") - 1.0) < 1e-6


def test_make_cosine_fn_orthogonal_vectors_cosine_zero():
    emb = lambda texts: np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)  # noqa: E731
    assert abs(make_cosine_fn(emb)("x", "y")) < 1e-6


def test_make_cosine_fn_encode_failure_returns_none():
    def emb(texts):
        raise RuntimeError("boom")

    assert make_cosine_fn(emb)("x", "y") is None


def test_gate_embedder_disabled_by_env_returns_none(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_SEARCH_DIRECT_SEMANTIC", "0")
    monkeypatch.setattr(embedding_gate, "_GATE_EMBEDDER", None)  # reset singleton cache
    assert gate_embedder() is None
