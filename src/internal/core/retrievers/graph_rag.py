"""Graph RAG: entity-driven retrieval expansion.

Augments standard vector/BM25 retrieval with a lightweight knowledge-graph pass:
  1. Run an initial search to get top-k seed documents.
  2. Extract named entities and acronyms from those documents.
  3. Run additional searches using the top entities as queries.
  4. Fuse all result sets with weighted RRF, the seed list weighted highest.

Despite the name this is entity-driven query expansion, not graph traversal:
there is no stored graph. Documents that share an entity with the seeds can
surface even when the original query did not retrieve them.

Usage:
    from src.internal.core.retrievers.graph_rag import graph_rag_search
    results = graph_rag_search("What is dense retrieval?", service=svc, top_k=10)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from src.internal.core.retrievers.backends.base import RetrievalResult
from src.internal.core.retrievers.fusion import variant_weighted_rrf_fuse
from src.internal.core.retrievers.service import RetrievalService

logger = logging.getLogger(__name__)

# Regex for multi-word capitalized phrases (e.g., "Dense Retrieval", "BM25 Ranking")
# and standalone acronyms (e.g., "FAISS", "RAG", "NLP").
_MULTI_WORD_CAP = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]+\b")

# Structured-abstract section labels ("RESULTS:", "MAIN OUTCOME MEASURES:") at
# the start of the text or of a sentence. They are shared by every structured
# abstract, so they make the most "connected" and least useful entities.
_SECTION_LABEL = re.compile(r"(?:^|(?<=[.!?]))\s*[A-Z]{2,}(?:\s+[A-Z]{2,})*\s*:")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_BOILERPLATE = re.compile(r"©|\bcopyright\b|all rights reserved", re.IGNORECASE)

_MIN_ENTITY_LEN = 2  # skip single-char acronyms like "I"
# Two-letter acronyms without a digit are mostly statistics and generic
# abbreviations (CI, OR, US); "E5" keeps its digit. "AI" and "ML" are casualties.
_MIN_LETTER_ACRONYM_LEN = 3
_STOPWORDS = frozenset(
    {
        "We",
        "Our",
        "In",
        "On",
        "At",
        "By",
        "To",
        "Of",
        "As",
        "It",
        "Its",
        "Is",
        "Are",
        "Was",
        "Were",
        "However",
        "Thus",
        "After",
        "During",
        "While",
        "Among",
        "The",
        "This",
        "That",
        "These",
        "Those",
        "There",
        "Here",
        "When",
        "Where",
        "Which",
        "What",
        "How",
        "And",
        "But",
        "For",
        "With",
        "From",
        "Into",
        "Over",
        "Also",
        "Each",
        "Both",
    }
)


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------


def extract_entities(text: str) -> list[str]:
    """Extract named entities and acronyms from a text snippet.

    Section labels and copyright sentences are dropped first, and stopwords
    are trimmed from phrase edges ("In Dense Retrieval" -> "Dense Retrieval").
    Returns a deduplicated list preserving first-seen order.
    """
    text = " ".join(
        sentence
        for sentence in _SENTENCE_SPLIT.split(_SECTION_LABEL.sub(" ", text))
        if not _BOILERPLATE.search(sentence)
    )
    candidates: list[str] = []
    for m in _MULTI_WORD_CAP.finditer(text):
        words = m.group().split()
        while words and words[0] in _STOPWORDS:
            words.pop(0)
        while words and words[-1] in _STOPWORDS:
            words.pop()
        if len(words) >= 2:
            candidates.append(" ".join(words))
    for m in _ACRONYM.finditer(text):
        tok = m.group()
        if len(tok) < _MIN_ENTITY_LEN or tok in _STOPWORDS:
            continue
        if len(tok) < _MIN_LETTER_ACRONYM_LEN and not any(c.isdigit() for c in tok):
            continue
        candidates.append(tok)

    seen: set[str] = set()
    result: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


# ---------------------------------------------------------------------------
# Entity graph (in-memory, built from a result batch)
# ---------------------------------------------------------------------------


@dataclass
class EntityGraph:
    """Lightweight co-occurrence graph built from a batch of retrieval results.

    Useful for offline analysis (e.g., inspecting which entities cluster together)
    or as a pre-filtering step before issuing expansion queries.
    """

    doc_entities: dict[str, set[str]] = field(default_factory=dict)
    entity_docs: dict[str, set[str]] = field(default_factory=dict)
    entity_cooccur: dict[str, set[str]] = field(default_factory=dict)

    def add_document(self, doc_id: str, entities: list[str]) -> None:
        self.doc_entities.setdefault(doc_id, set()).update(entities)
        for entity in entities:
            self.entity_docs.setdefault(entity, set()).add(doc_id)
            for other in entities:
                if other != entity:
                    self.entity_cooccur.setdefault(entity, set()).add(other)

    def neighbors(self, entity: str) -> set[str]:
        """Return entities that co-occur with *entity* in any document."""
        return self.entity_cooccur.get(entity, set())

    def docs_for_entity(self, entity: str) -> set[str]:
        """Return all doc_ids that mention *entity*."""
        return self.entity_docs.get(entity, set())


def build_entity_graph(results: list[RetrievalResult]) -> EntityGraph:
    """Build an EntityGraph from a list of retrieval results."""
    graph = EntityGraph()
    for r in results:
        entities = extract_entities(r.title + ". " + r.text)
        graph.add_document(r.doc_id, entities)
    return graph


# ---------------------------------------------------------------------------
# Graph RAG search
# ---------------------------------------------------------------------------


def graph_rag_search(
    query: str,
    *,
    service: RetrievalService,
    top_k: int = 10,
    initial_k: int = 5,
    max_entity_queries: int = 3,
    rrf_k: int = 60,
    seed_weight: float = 3.0,
    executed_queries: list[str] | None = None,
) -> list[RetrievalResult]:
    """Graph-augmented retrieval via entity-driven query expansion.

    Steps:
      1. Seed search: retrieve *initial_k* docs for *query*.
      2. Extract entities from seed docs, in first-seen order.
      3. Run up to *max_entity_queries* additional searches, one per entity.
      4. Fuse with RRF, the seed list weighted *seed_weight* and each
         expansion list 1.0, and return the top *top_k* docs. The default of
         3 was chosen on NFCorpus dev (examples/benchmark_graph_rag.py); with
         equal weights the entity lists outvote the query itself.

    When *executed_queries* is given, the seed query and every expansion
    query that succeeded are appended to it. Falls back to the seed results
    if expansion produces nothing.
    """
    seed_results, _ = service.search(query, top_k=initial_k)
    if executed_queries is not None:
        executed_queries.append(query)
    if not seed_results:
        return []

    all_entities: list[str] = []
    for r in seed_results:
        for e in extract_entities(r.title + ". " + r.text):
            if e not in all_entities:
                all_entities.append(e)

    expansion_lists: list[list[RetrievalResult]] = []
    for entity in all_entities[:max_entity_queries]:
        try:
            exp_results, _ = service.search(entity, top_k=top_k)
        except Exception as exc:
            logger.warning("Graph expansion query %r failed: %s", entity, exc)
            continue
        if executed_queries is not None:
            executed_queries.append(entity)
        if exp_results:
            expansion_lists.append(exp_results)

    if not expansion_lists:
        return seed_results[:top_k]

    fused = variant_weighted_rrf_fuse(
        [seed_results] + expansion_lists,
        [seed_weight] + [1.0] * len(expansion_lists),
        rrf_k=rrf_k,
    )
    return fused[:top_k]
