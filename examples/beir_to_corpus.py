"""Convert a BEIR benchmark dataset into the demo corpus.jsonl format.

The demo retrieval server (`src.app.http.retrieval_demo`) loads a
JSONL corpus where each line is:

    {"id": ..., "title": ..., "contents": ..., "metadata": {"acl": ["public"]}}

BEIR's loader hands back `corpus[doc_id] = {"title": ..., "text": ...}`, which
maps 1:1 onto that shape. This script downloads a BEIR dataset (cached under
--data_dir) and writes the converted corpus.

Usage (run as a module, like the other examples -- this imports `src`):
    python3 -m examples.beir_to_corpus --dataset nfcorpus
    python3 -m examples.beir_to_corpus --dataset scifact --out data/corpus_scifact.jsonl

The converted corpus is registered in data/corpora.json, so the servers can
load it by name:
    python3 -m src.app.http.retrieval_demo --corpus nfcorpus

--corpus_path still works, and is the fallback if registration fails.

Install BEIR first:  pip install beir
"""

from __future__ import annotations

import argparse
import json
import os

from src.internal.service.corpus_registry_service import (
    DEFAULT_MANIFEST_PATH,
    register_corpus,
)

# Datasets that ship a corpus.jsonl via the public BEIR mirror. Sizes are
# approximate doc counts, smallest first — nfcorpus downloads in seconds.
# `domain` and `source` are the manifest fields; `source` becomes the label on
# the citation card, so it is the dataset's proper name rather than the CLI slug.
SUPPORTED = {
    "nfcorpus": {
        "size": "~3.6K docs",
        "domain": "medical/nutrition",
        "source": "NFCorpus",
    },
    "scifact": {
        "size": "~5K docs",
        "domain": "scientific claims",
        "source": "SciFact Corpus",
    },
    "scidocs": {
        "size": "~25K docs",
        "domain": "citation prediction",
        "source": "SciDocs",
    },
    "arguana": {
        "size": "~8.7K docs",
        "domain": "argument retrieval",
        "source": "ArguAna",
    },
    "fiqa": {"size": "~57K docs", "domain": "financial QA", "source": "FiQA"},
    "trec-covid": {
        "size": "~171K docs",
        "domain": "COVID-19 literature",
        "source": "TREC-COVID",
    },
}

BEIR_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
)


def _load_beir_corpus(dataset: str, data_dir: str) -> dict[str, dict]:
    """Download (if needed) and load a BEIR dataset's corpus."""
    try:
        from beir import util as beir_util
        from beir.datasets.data_loader import GenericDataLoader
    except ImportError as exc:
        raise SystemExit(
            "This script requires the 'beir' package. Install with: pip install beir"
        ) from exc

    dataset_path = os.path.join(data_dir, dataset)
    if not os.path.exists(dataset_path):
        beir_util.download_and_unzip(BEIR_URL.format(name=dataset), data_dir)

    # qrels need a split; the corpus itself is split-independent, so any split loads it.
    corpus, _, _ = GenericDataLoader(dataset_path).load(split="test")
    return corpus


def convert(dataset: str, out_path: str, data_dir: str, limit: int | None) -> int:
    corpus = _load_beir_corpus(dataset, data_dir)
    written = 0
    with open(out_path, "w") as f:
        for doc_id, doc in corpus.items():
            if limit is not None and written >= limit:
                break
            title = doc.get("title", "") or ""
            contents = doc.get("text", "") or ""
            if not contents.strip():
                continue  # skip empty docs — they'd only ever score 0
            record = {
                "id": doc_id,
                "title": title,
                "contents": contents,
                "metadata": {"acl": ["public"]},
            }
            f.write(json.dumps(record) + "\n")
            written += 1
    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a BEIR dataset into demo corpus.jsonl format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Supported datasets:\n"
        + "\n".join(
            f"  {name:14} {meta['size']} ({meta['domain']})"
            for name, meta in SUPPORTED.items()
        ),
    )
    parser.add_argument(
        "--dataset",
        default="nfcorpus",
        help=f"BEIR dataset name (default: nfcorpus). Known: {', '.join(SUPPORTED)}",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSONL path (default: data/corpus_<dataset>.jsonl)",
    )
    parser.add_argument(
        "--data_dir",
        default="data/beir",
        help="Where BEIR downloads/caches datasets (default: data/beir)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the number of documents written (default: all)",
    )
    return parser


def parse_args() -> argparse.Namespace:
    return _build_parser().parse_args()


def main() -> None:
    args = parse_args()
    out_path = args.out or f"data/corpus_{args.dataset}.jsonl"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    count = convert(args.dataset, out_path, args.data_dir, args.limit)
    print(f"Wrote {count} documents to {out_path}")

    # Writing the .jsonl is only half of it: `--corpus <name>` resolves through
    # the manifest, so an unregistered corpus is reachable only by full path.
    meta = SUPPORTED.get(args.dataset, {})
    try:
        register_corpus(
            args.dataset,
            corpus_path=out_path,
            doc_count=count,
            domain=meta.get("domain"),
            source=meta.get("source"),
        )
    except ValueError as exc:
        # The corpus file is already on disk and usable; a manifest the user
        # broke by hand must not make a successful conversion look failed.
        print(f"Could not register the corpus: {exc}")
        print(
            "Run the demo server with:\n"
            f"  python3 -m src.app.http.retrieval_demo --corpus_path {out_path}"
        )
        return

    print(f"Registered corpus {args.dataset!r} in {DEFAULT_MANIFEST_PATH}")
    print(
        "Run the demo server with:\n"
        f"  python3 -m src.app.http.retrieval_demo --corpus {args.dataset}"
    )


if __name__ == "__main__":
    main()
