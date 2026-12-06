"""Turn an uploaded file into corpus documents ({id, title, contents, metadata}).

- ``.jsonl``: one document per line, as the corpus files already are. A line
  needs ``contents`` (or ``text``); ``id``, ``title`` and ``metadata`` are kept.
- ``.txt`` / ``.md``: plain text, split into passages so each document stays a
  searchable size. A :class:`ProcessRule` says how: the automatic rule uses the
  indexer's paragraph-aware splitter; a custom one sets the passage size, the
  separators to split on and the clean-up to apply first.

Reading a file (:func:`read_upload`) and splitting it (:func:`split_upload`) are
separate steps so their progress can be reported. A file is all or nothing: any
problem raises :class:`UploadError` and none of its documents are added.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from src.internal.core.indexing.chunking import (
    _split_text,
    _split_text_recursive,
    _split_token_window,
    _token_count,
)

ALLOWED_EXTENSIONS = (".jsonl", ".txt", ".md")
#: Words per passage, and words repeated between neighbouring passages.
PASSAGE_WORDS = 300
PASSAGE_OVERLAP = 30

_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_SPACES = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n\s*\n\s*\n+")


@dataclass(frozen=True, slots=True)
class ProcessRule:
    """How .txt and .md text becomes passages (.jsonl lines are documents already)."""

    chunk_size: int = PASSAGE_WORDS
    chunk_overlap: int = PASSAGE_OVERLAP
    # None: the paragraph-aware splitter. Otherwise split on these, coarsest
    # first, keeping code blocks and tables whole where they fit; word
    # boundaries are the last resort, so no passage outgrows chunk_size.
    separators: tuple[str, ...] | None = None
    # Collapse runs of spaces and tabs, and of blank lines.
    remove_extra_space: bool = False
    remove_url_and_email: bool = False


AUTOMATIC = ProcessRule()


class UploadError(ValueError):
    """The file cannot become documents; the message says why."""


def extension(filename: str) -> str:
    return os.path.splitext(filename)[1].lower()


def read_upload(filename: str, data: bytes) -> str:
    """The file's text, once its type and encoding are known to be usable."""
    ext = extension(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadError(
            f"Unsupported file type {ext or '(none)'}; use .jsonl, .txt or .md."
        )
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadError("The file is not UTF-8 text.") from exc


def split_upload(filename: str, text: str, rule: ProcessRule = AUTOMATIC) -> list[dict]:
    """The documents in a file's text; ``rule`` applies to .txt and .md only."""
    if extension(filename) == ".jsonl":
        documents = _parse_jsonl(text)
    else:
        documents = _parse_text(filename, text, rule)
    if not documents:
        raise UploadError("The file has no documents.")
    return documents


def parse_upload(
    filename: str, data: bytes, rule: ProcessRule = AUTOMATIC
) -> list[dict]:
    return split_upload(filename, read_upload(filename, data), rule)


def _parse_jsonl(text: str) -> list[dict]:
    documents = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise UploadError(f"Line {number}: not valid JSON ({exc.msg}).") from exc
        if not isinstance(row, dict):
            raise UploadError(f"Line {number}: expected a JSON object.")
        contents = row.get("contents", row.get("text"))
        if not isinstance(contents, str) or not contents.strip():
            raise UploadError(f"Line {number}: needs non-empty contents (or text).")
        metadata = row.get("metadata")
        if metadata is None:
            metadata = {}
        elif not isinstance(metadata, dict):
            raise UploadError(f"Line {number}: metadata must be an object.")
        title = row.get("title")
        documents.append(
            {
                "id": None if row.get("id") is None else str(row["id"]),
                "title": None if title is None else str(title),
                "contents": contents,
                "metadata": metadata,
            }
        )
    return documents


def _clean(text: str, rule: ProcessRule) -> str:
    if rule.remove_url_and_email:
        # E-mail addresses first: a URL pattern would leave their local part.
        text = _URL.sub("", _EMAIL.sub("", text))
    if rule.remove_extra_space:
        text = _BLANK_LINES.sub("\n\n", _SPACES.sub(" ", text))
        text = "\n".join(line.strip() for line in text.split("\n"))
    return text


def _split(text: str, rule: ProcessRule) -> list[str]:
    size, overlap = rule.chunk_size, rule.chunk_overlap
    if rule.separators is None:
        return _split_text(text, size, overlap)
    passages = []
    for chunk in _split_text_recursive(text, size, overlap, list(rule.separators)):
        # A piece no separator could break is cut at word boundaries.
        if _token_count(chunk) > size:
            passages.extend(_split_token_window(chunk, size, overlap))
        else:
            passages.append(chunk)
    return passages


def _parse_text(filename: str, text: str, rule: ProcessRule) -> list[dict]:
    text = _clean(text, rule).strip()
    if not text:
        return []
    stem = os.path.splitext(os.path.basename(filename))[0] or "document"
    heading = _HEADING.search(text) if extension(filename) == ".md" else None
    title = heading.group(1).strip() if heading else stem
    if heading is not None and heading.start() == 0:
        # A leading title heading names the passages; it is not a passage.
        text = text[heading.end() :].strip()
        if not text:
            return []
    passages = _split(text, rule)
    total = len(passages)
    return [
        {
            "id": f"{stem}-{i}",
            "title": title if total == 1 else f"{title} ({i}/{total})",
            "contents": passage,
            "metadata": {"filename": filename},
        }
        for i, passage in enumerate(passages, start=1)
    ]
