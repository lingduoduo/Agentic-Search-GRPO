"""Benchmark graph (entity-expansion) retrieval against plain search on BEIR.

Every arm runs through the real ``RetrievalService`` over an in-memory backend
(BM25, optionally fused with e5 dense), so the comparison isolates what
``graph_rag_search`` adds. Arms:

  baseline    service.search(query, top_k=10)
  pre-fix     the original algorithm: original regex extraction, entities in
              first-seen order, every result list weighted equally
  oldx+wN     original extraction, seed_weight=N (isolates the weight)
  fixed+wN    production graph_rag_search: cleaned extraction, seed_weight=N

``seed_weight`` is chosen among the ``fixed`` arms on the dev split (BEIR
"validation", or "train" when a dataset has none) and only then reported on
test, so the headline number is not fitted to the queries it is reported on.
Metric: nDCG@10 over graded qrels, with paired bootstrap CIs.

Usage:
    python3 -m examples.benchmark_graph_rag                       # NFCorpus, BM25
    python3 -m examples.benchmark_graph_rag --dataset scifact
    python3 -m examples.benchmark_graph_rag --dense intfloat/e5-base-v2 \\
        --embedding_cache /tmp/nfcorpus-e5.npy
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.internal.core.retrievers.backends.base import RetrievalBackend, RetrievalResult
from src.internal.core.retrievers.fusion import variant_weighted_rrf_fuse
from src.internal.core.retrievers.graph_rag import graph_rag_search
from src.internal.core.retrievers.service import RetrievalService

SEED_WEIGHTS = (1.0, 1.5, 2.0, 3.0, 5.0)
TOP_K = 10


def load_beir(dataset: str):
    """Corpus, query text, and qrels per split ({"dev": ..., "test": ...})."""
    from datasets import load_dataset

    corpus = {
        r["_id"]: (r["title"], r["text"])
        for r in load_dataset(f"BeIR/{dataset}", "corpus", split="corpus")
    }
    queries = {
        r["_id"]: r["text"]
        for r in load_dataset(f"BeIR/{dataset}", "queries", split="queries")
    }
    all_qrels = load_dataset(f"BeIR/{dataset}-qrels")
    dev_split = "validation" if "validation" in all_qrels else "train"
    splits = {}
    for name, split in (("dev", dev_split), ("test", "test")):
        qrels: dict[str, dict[str, int]] = defaultdict(dict)
        for r in all_qrels[split]:
            if r["score"] > 0:
                qrels[str(r["query-id"])][str(r["corpus-id"])] = int(r["score"])
        splits[name] = ({q: queries[q] for q in qrels if q in queries}, dict(qrels))
    return corpus, splits


class InMemoryBackend(RetrievalBackend):
    """Okapi BM25 (k1=0.9, b=0.4, the Pyserini defaults) plus optional e5 dense."""

    def __init__(
        self,
        corpus: dict[str, tuple[str, str]],
        dense_model: str | None,
        embedding_cache: Path | None = None,
    ):
        from sklearn.feature_extraction.text import CountVectorizer

        self._ids = list(corpus)
        self._docs = [corpus[i] for i in self._ids]
        texts = [f"{t} {b}" for t, b in self._docs]
        self._vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
        tf = self._vec.fit_transform(texts).tocsc().astype(np.float64)
        n, k1, b = tf.shape[0], 0.9, 0.4
        dl = np.asarray(tf.sum(axis=1)).ravel()
        df = np.diff(tf.indptr)
        self._idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
        tf.data = tf.data * (k1 + 1) / denom
        self._weights = tf.tocsc()
        self._encoder = None
        if dense_model:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(dense_model)
            self._encoder.max_seq_length = 256  # bounds memory on small machines
            if embedding_cache and embedding_cache.exists():
                self._doc_vecs = np.load(embedding_cache)
            else:
                self._doc_vecs = self._encoder.encode(
                    [f"passage: {t}" for t in texts],
                    batch_size=16,
                    normalize_embeddings=True,
                    show_progress_bar=True,
                )
                if embedding_cache:
                    np.save(embedding_cache, self._doc_vecs)
            # RetrievalService runs the dense leg on a worker thread, and MPS
            # encode calls from worker threads deadlock; queries are cheap on CPU.
            self._encoder.to("cpu")

    def _results(self, scores: np.ndarray, top_k: int) -> list[RetrievalResult]:
        top = np.argsort(-scores)[:top_k]
        return [
            RetrievalResult(
                doc_id=self._ids[i],
                title=self._docs[i][0],
                text=self._docs[i][1],
                url=None,
                score=float(scores[i]),
            )
            for i in top
            if scores[i] > 0
        ]

    def search_sparse(self, query, top_k, filters=None):
        terms = self._vec.transform([query]).indices
        if not len(terms):
            return []
        scores = self._weights[:, terms] @ self._idf[terms]
        return self._results(np.asarray(scores).ravel(), top_k)

    def search_dense(self, query, top_k, filters=None):
        if self._encoder is None:
            raise NotImplementedError("no dense model")
        q = self._encoder.encode([f"query: {query}"], normalize_embeddings=True)[0]
        return self._results(self._doc_vecs @ q, top_k)


class CachedService:
    """Memoizes service.search: arms share their seed and entity queries."""

    def __init__(self, service: RetrievalService):
        self._search = lru_cache(maxsize=None)(
            lambda q, k: tuple(service.search(q, top_k=k)[0])
        )

    def search(self, query, top_k=5, filters=None):
        return list(self._search(query, top_k)), "cached"


_OLD_PHRASE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
_OLD_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]+\b")
_OLD_STOPWORDS = frozenset(
    "The This That These Those There Here When Where Which What How And But "
    "For With From Into Over Also Each Both".split()
)


def original_extract_entities(text: str) -> list[str]:
    """``extract_entities`` before the cleanup, verbatim, for the pre-fix arms."""
    found = [m.group() for m in _OLD_PHRASE.finditer(text)]
    found += [
        t
        for t in (m.group() for m in _OLD_ACRONYM.finditer(text))
        if len(t) >= 2 and t not in _OLD_STOPWORDS
    ]
    return list(dict.fromkeys(found))


def first_seen_graph_search(
    query,
    service,
    extractor,
    top_k=TOP_K,
    initial_k=5,
    max_queries=3,
    seed_weight=1.0,
):
    """graph_rag_search with a pluggable extractor, for the original-extraction arms."""
    seeds, _ = service.search(query, top_k=initial_k)
    if not seeds:
        return []
    entities: list[str] = []
    for r in seeds:
        for e in extractor(r.title + ". " + r.text):
            if e not in entities:
                entities.append(e)
    lists = [service.search(e, top_k=top_k)[0] for e in entities[:max_queries]]
    lists = [x for x in lists if x]
    if not lists:
        return seeds[:top_k]
    weights = [seed_weight] + [1.0] * len(lists)
    return variant_weighted_rrf_fuse([seeds] + lists, weights)[:top_k]


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = TOP_K) -> float:
    dcg = sum(
        (2 ** rels.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k])
    )
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def paired_ci(a: list[float], b: list[float], n: int = 10_000, seed: int = 0):
    """Mean of b - a with a 95% paired bootstrap CI over queries."""
    diffs = np.array(b) - np.array(a)
    rng = random.Random(seed)
    idx = range(len(diffs))
    means = sorted(
        float(np.mean(diffs[rng.choices(idx, k=len(diffs))])) for _ in range(n)
    )
    return float(diffs.mean()), means[int(0.025 * n)], means[int(0.975 * n)]


def run_split(service, queries, qrels, seed_weights) -> dict[str, list[float]]:
    old = original_extract_entities
    arms = {
        "baseline": lambda q: service.search(q, top_k=TOP_K)[0],
        "pre-fix": lambda q: first_seen_graph_search(q, service, old),
    }
    for w in seed_weights:
        arms[f"oldx+w{w:g}"] = lambda q, w=w: first_seen_graph_search(
            q, service, old, seed_weight=w
        )
    for w in seed_weights:
        arms[f"fixed+w{w:g}"] = lambda q, w=w: graph_rag_search(
            q, service=service, top_k=TOP_K, seed_weight=w
        )
    scores: dict[str, list[float]] = {name: [] for name in arms}
    for qid, text in queries.items():
        for name, arm in arms.items():
            ranked = [r.doc_id for r in arm(text)]
            scores[name].append(ndcg_at_k(ranked, qrels[qid]))
    return scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--dense", default=None, help="e5 model, e.g. intfloat/e5-base-v2"
    )
    parser.add_argument("--dataset", default="nfcorpus", help="BEIR name on the Hub")
    parser.add_argument(
        "--embedding_cache", type=Path, default=None, help=".npy for doc vectors"
    )
    parser.add_argument("--output", type=Path, default=None, help="write JSON results")
    args = parser.parse_args(argv)

    corpus, splits = load_beir(args.dataset)
    (dev_q, dev_rels), (test_q, test_rels) = splits["dev"], splits["test"]
    backend = InMemoryBackend(corpus, args.dense, args.embedding_cache)
    service = CachedService(RetrievalService(backend))
    backend_name = args.dataset + (f" bm25+{args.dense}" if args.dense else " bm25")

    dev = run_split(service, dev_q, dev_rels, SEED_WEIGHTS)
    weighted = [f"fixed+w{w:g}" for w in SEED_WEIGHTS]
    best = max(weighted, key=lambda name: np.mean(dev[name]))
    print(f"\n{backend_name} — dev ({len(dev_q)} queries) nDCG@10")
    for name, vals in dev.items():
        print(
            f"  {name:14s} {np.mean(vals):.4f}{'  <- selected' if name == best else ''}"
        )

    test = run_split(service, test_q, test_rels, SEED_WEIGHTS)
    report = {"backend": backend_name, "selected_on_dev": best, "test": {}}
    print(f"\n{backend_name} — test ({len(test_q)} queries) nDCG@10, delta vs baseline")
    for name, vals in test.items():
        mean, lo, hi = paired_ci(test["baseline"], vals)
        report["test"][name] = {
            "ndcg@10": float(np.mean(vals)),
            "delta": [mean, lo, hi],
        }
        print(f"  {name:14s} {np.mean(vals):.4f}  {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    mean, lo, hi = paired_ci(test["pre-fix"], test[best])
    report["selected_vs_pre_fix"] = [mean, lo, hi]
    print(f"\n  {best} vs pre-fix: {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    report["dev"] = {name: float(np.mean(v)) for name, v in dev.items()}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
