"""Lightweight offline TF-IDF cosine vector index for hybrid GraphRAG retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter

from .models import Chunk, RetrievalHit

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-_]+")
_STOPWORDS = {
    "is",
    "by",
    "in",
    "on",
    "to",
    "of",
    "be",
    "it",
    "at",
    "or",
    "as",
    "an",
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "are",
    "was",
    "were",
    "what",
    "which",
    "how",
    "our",
    "their",
    "across",
    "about",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class OfflineVectorIndex:
    """Deterministic TF-IDF vector index supporting ACL pre-filtering."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._tf: dict[str, Counter[str]] = {}
        self._df: Counter[str] = Counter()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                continue
            tokens = tokenize(f"{chunk.title} {chunk.text}")
            counts = Counter(tokens)
            self._chunks[chunk.chunk_id] = chunk
            self._tf[chunk.chunk_id] = counts
            for term in counts:
                self._df[term] += 1

    def _tfidf_vector(self, counts: Counter[str]) -> dict[str, float]:
        doc_count = max(len(self._chunks), 1)
        vec: dict[str, float] = {}
        for term, freq in counts.items():
            df = self._df.get(term, 0)
            idf = math.log((doc_count + 1) / (df + 1)) + 1.0
            vec[term] = (1.0 + math.log(freq)) * idf
        return vec

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(val * b.get(term, 0.0) for term, val in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[RetrievalHit]:
        query_counts = Counter(tokenize(query))
        if not query_counts:
            return []
        q_vec = self._tfidf_vector(query_counts)

        hits: list[RetrievalHit] = []
        for chunk_id, chunk in self._chunks.items():
            if allowed_chunk_ids is not None and chunk_id not in allowed_chunk_ids:
                continue
            c_vec = self._tfidf_vector(self._tf[chunk_id])
            score = self._cosine(q_vec, c_vec)
            if score > 0.0:
                hits.append(
                    RetrievalHit(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        title=chunk.title,
                        text=chunk.text,
                        score=round(score, 4),
                        channel="vector",
                    )
                )

        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]
