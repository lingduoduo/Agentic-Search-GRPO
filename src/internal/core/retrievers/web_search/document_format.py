"""The result-document shape every web-search provider returns."""

from __future__ import annotations


def format_document(
    title: str | None,
    content: str | None,
    url: str | None = None,
) -> dict[str, dict[str, str]]:
    normalized_title = title or "No title."
    normalized_content = content or "No snippet available."
    document = {
        "title": normalized_title,
        "contents": f'"{normalized_title}"\n{normalized_content}',
    }
    if url:
        document["url"] = url
    return {"document": document}
