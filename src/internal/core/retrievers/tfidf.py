"""In-memory TF-IDF retriever over a list of corpus documents (no index, no Java)."""

from __future__ import annotations

import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _load_corpus(corpus_path: str) -> list[dict]:
    docs = []
    with open(corpus_path) as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


class TfidfRetriever:
    def __init__(self, corpus_path: str) -> None:
        self._build(_load_corpus(corpus_path))

    @classmethod
    def from_docs(cls, docs: list[dict]) -> "TfidfRetriever":
        obj = cls.__new__(cls)
        obj._build(docs)
        return obj

    def _build(self, docs: list[dict]) -> None:
        self._docs = docs
        texts = [
            f"{d.get('title', '')} {d.get('contents', d.get('text', ''))}"
            for d in self._docs
        ]
        self._vec = TfidfVectorizer(stop_words="english")
        self._matrix = self._vec.fit_transform(texts)

    def retrieve(self, queries: list[str], topk: int) -> list[list[dict]]:
        results = []
        q_matrix = self._vec.transform(queries)
        scores = cosine_similarity(q_matrix, self._matrix)
        for row_scores in scores:
            # Drop zero-relevance docs (no shared terms) so a query absent from
            # the corpus returns nothing instead of arbitrary top-k filler.
            ranked = sorted(
                (pair for pair in enumerate(row_scores) if pair[1] > 0.0),
                key=lambda x: x[1],
                reverse=True,
            )[:topk]
            results.append(
                [
                    {
                        "document": {
                            "id": self._docs[i].get("id", str(i)),
                            "title": self._docs[i].get("title", ""),
                            "text": self._docs[i].get(
                                "contents", self._docs[i].get("text", "")
                            ),
                            "url": self._docs[i].get("url"),
                            # Forward corpus metadata (incl. the per-document
                            # "source") so result cards can show a real origin.
                            "metadata": self._docs[i].get("metadata") or {},
                        },
                        "score": float(score),
                    }
                    for i, score in ranked
                ]
            )
        return results
