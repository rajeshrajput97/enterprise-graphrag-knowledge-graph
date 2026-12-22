"""Deterministic sentence-aware document chunker with provenance metadata."""

from __future__ import annotations

import re
from .models import Chunk, Document

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def chunk_document(
    document: Document,
    max_chars: int = 420,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Split a document into overlapping sentence-aligned chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences cannot be negative")

    text = document.text.strip()
    if not text:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if not sentences:
        return []

    chunks: list[Chunk] = []
    start = 0
    chunk_index = 0

    while start < len(sentences):
        current: list[str] = []
        char_len = 0
        idx = start
        while idx < len(sentences):
            sent = sentences[idx]
            projected = char_len + len(sent) + (1 if current else 0)
            if current and projected > max_chars:
                break
            current.append(sent)
            char_len = projected
            idx += 1

        chunk_text = " ".join(current)
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}#c{chunk_index}",
                doc_id=document.doc_id,
                title=document.title,
                text=chunk_text,
                source=document.source,
                access_groups=document.access_groups,
                chunk_index=chunk_index,
            )
        )
        chunk_index += 1

        if idx >= len(sentences):
            break

        next_start = max(start + 1, idx - overlap_sentences)
        start = next_start

    return chunks
