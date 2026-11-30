# Graph search (entity query expansion) on BEIR

Evidence for `src/internal/core/retrievers/graph_rag.py`, served as
`POST /internal/search/graph`. Despite the name, this is not a knowledge graph:
it searches, extracts capitalized phrases and acronyms from the top 5 results,
searches again for up to 3 of them, and fuses the lists with RRF.

**Verdict: graph search scores below plain search on both corpora tested, before
and after the fixes below. Do not use it as a default retrieval mode.** The
fixes cut the loss roughly in half; none closes it.

Reproduce:

```bash
python -m examples.benchmark_graph_rag --dataset nfcorpus
python -m examples.benchmark_graph_rag --dataset scifact
python -m examples.benchmark_graph_rag --dense intfloat/e5-base-v2 \
  --embedding_cache /tmp/nfcorpus-e5-base.npy
```

Every arm runs through the real `RetrievalService` over an in-memory backend
(BM25 with k1=0.9, b=0.4; optionally fused with e5-base-v2), so the only thing
that differs between arms is what graph search adds. Metric is nDCG@10 over the
graded qrels. Intervals are 95% paired bootstrap CIs over queries.

**Nothing reported on a test split was tuned on it.** `seed_weight` was chosen
on the dev split (BEIR `validation` for NFCorpus, `train` for SciFact, which has
no validation split) and the extraction rules were written while looking at
NFCorpus text only. SciFact was not inspected before its numbers were taken, so
it is the held-out check on both.

## Results (test split, nDCG@10)

| Arm | NFCorpus BM25 (323 q) | NFCorpus hybrid (323 q) | SciFact BM25 (300 q) |
|---|---|---|---|
| Plain search | **0.3062** | **0.3554** | **0.6601** |
| Graph, pre-fix | 0.2301 (−0.076) | 0.2392 (−0.116) | 0.6019 (−0.058) |
| Graph, seed weight only (w=3) | 0.2650 (−0.041) | 0.2998 (−0.056) | 0.6233 (−0.037) |
| Graph, shipped (cleaned extraction, w=3) | 0.2651 (−0.041) | 0.2968 (−0.059) | 0.6206 (−0.040) |
| Shipped vs pre-fix | **+0.035** [+0.025, +0.045] | **+0.058** [+0.046, +0.070] | **+0.019** [+0.007, +0.031] |

"Hybrid" is BM25 fused with e5-base-v2 by `RetrievalService`'s own RRF. Graph
search loses more against it, because plain hybrid search is the stronger
baseline and the entity lists dilute it the same way.

Dev selected w=3 on both NFCorpus backends. SciFact's dev split selected w=5
(dev 0.6271 against 0.6263 for w=3). Its test score at w=5 is 0.6208, the same
as at w=3 within noise.

## What each change did

**Seed weight (kept, default 3).** The seed list was fused with equal weight to
each of the 3 entity lists, so the entity searches outvoted the user's query 3
to 1. Weighting the seed list 3× recovers about half of the loss on both
corpora. Gains flatten past w=3 because the seed search returns only 5 documents
while graph search returns 10: slots 6–10 are always filled from entity lists,
whatever the weight. With 10 seed documents and a near-infinite weight, graph
search only ties plain search (NFCorpus dev 0.2684 vs 0.2670), so the expansion
lists add nothing even in the most favourable setup.

**Extraction cleanup (kept; no measurable effect on retrieval quality).** The
original regex picked structured-abstract section labels and boilerplate. The
most frequent NFCorpus expansion queries were `RESULTS`, `BACKGROUND`, `METHODS`,
`CI` and `Elsevier Inc`. The cleanup drops sentence-initial ALL-CAPS labels
followed by a colon, sentences with copyright markers, two-letter acronyms
without a digit (`CI`, `OR`, `US`; `AI` and `ML` are casualties), and stopwords
at phrase edges (`Methods We`). The top entities become `DNA`, `LDL`, `BMI`,
`CVD`, and `executed_queries` reads sensibly. nDCG does not move. Paired
against the original extraction at w=3 on BM25 test: NFCorpus +0.000
[−0.005, +0.005], SciFact −0.003 [−0.009, +0.004]. The hybrid difference is
−0.003 (no paired CI computed). Searching for a better entity still does not
retrieve documents relevant to the original question.

**Shared-entity ranking (tried, reverted).** Expanding the entities named by the
most seed documents first was neutral on NFCorpus and cost −0.030 nDCG@10 on
SciFact against first-seen order at the same weight. Entities shared across
abstracts tend to be generic, while the top seed's entities tend to be specific
to the query.

## What would have to change for it to help

The weak link is the expansion step itself, not its tuning. Plausible next
steps, none tried here:

- Seed with `top_k` documents (not 5) so expansion can only reorder or append.
- Keep an expansion list only when it overlaps the seed results, so off-topic
  entity searches are discarded rather than fused.
- Real entity linking (an NER model, or a known entity list), on a corpus where
  questions depend on entity relations (multi-hop QA) rather than on topical
  similarity, which is all NFCorpus and SciFact measure.

## Environment

Python 3.12.2, torch 2.11.0, sentence-transformers 6.2.0, scikit-learn 1.4.2,
on an 8 GB Apple Silicon machine. BM25 runs take about 10 seconds per dataset.
The hybrid run takes tens of minutes: document embedding is memory-bound at
8 GB (batch 16, 256-token cap), and queries are encoded on CPU because
`RetrievalService` calls the dense leg from a worker thread, where MPS encode
calls deadlocked.
