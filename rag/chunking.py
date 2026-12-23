"""Paragraph- and sentence-aware text chunking with configurable overlap."""

from __future__ import annotations

from collections.abc import Sequence

from rag.base import Document

_SEPARATORS = ("\n\n", "\n", ". ", " ")


def _find_split_point(text: str, start: int, end: int) -> int:
    """Pick the cleanest boundary inside `text[start:end]`, falling back to `end`."""
    window = text[start:end]
    min_pos = len(window) // 3
    for sep in _SEPARATORS:
        idx = window.rfind(sep, min_pos)
        if idx != -1:
            return start + idx + len(sep)
    return end


def split_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split `text` into overlapping chunks bounded by `chunk_size` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            end = _find_split_point(cleaned, start, end)

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= total_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_documents(
    docs: Sequence[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split raw `Document` objects into overlapping chunks preserving metadata."""
    chunked: list[Document] = []
    for doc in docs:
        pieces = split_text(
            doc.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, piece in enumerate(pieces):
            meta = dict(doc.metadata)
            meta["chunk_index"] = idx
            chunked.append(Document(text=piece, source=doc.source, metadata=meta))
    return chunked
