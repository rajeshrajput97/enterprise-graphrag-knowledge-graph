"""Grounded answer synthesis with inline citations and explicit abstention."""

from __future__ import annotations

from typing import Protocol

from .models import AnswerResult, Chunk, Citation
from .retriever import RetrievalBundle


class AnswerSynthesizer(Protocol):
    def synthesize(
        self,
        query: str,
        bundle: RetrievalBundle,
        chunks: dict[str, Chunk],
    ) -> AnswerResult: ...


class OfflineAnswerSynthesizer:
    """Deterministic grounded synthesizer that never fabricates facts outside retrieved evidence."""

    def synthesize(
        self,
        query: str,
        bundle: RetrievalBundle,
        chunks: dict[str, Chunk],
    ) -> AnswerResult:
        if not bundle.hits and not bundle.communities:
            return AnswerResult(
                query=query,
                plan=bundle.plan,
                answer=(
                    "Insufficient authorized evidence to answer this query. "
                    "No matching documents or graph relationships were accessible for your access groups."
                ),
                abstained=True,
                citations=(),
                graph_paths=(),
                community_ids=(),
                retrieved_chunks=(),
                filtered_out_chunks=bundle.filtered_out_chunks,
            )

        citations: list[Citation] = []
        evidence_lines: list[str] = []

        for hit in bundle.hits[:3]:
            chunk = chunks[hit.chunk_id]
            excerpt = chunk.text[:180].rstrip() + ("..." if len(chunk.text) > 180 else "")
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    source=chunk.source,
                    excerpt=excerpt,
                )
            )
            evidence_lines.append(f"- [{chunk.chunk_id}] {chunk.title}: {excerpt}")

        sections: list[str] = [f"Mode: {bundle.plan.mode.upper()} ({bundle.plan.reason})"]

        if bundle.graph_paths:
            sections.append(
                "Graph relationships: " + "; ".join(bundle.graph_paths[:4]) + "."
            )

        if bundle.communities:
            comm_lines = [f"- [{c.community_id}] {c.summary}" for c in bundle.communities[:3]]
            sections.append("Community themes:\n" + "\n".join(comm_lines))

        if evidence_lines:
            sections.append("Supporting evidence:\n" + "\n".join(evidence_lines))

        return AnswerResult(
            query=query,
            plan=bundle.plan,
            answer="\n\n".join(sections),
            abstained=False,
            citations=tuple(citations),
            graph_paths=tuple(bundle.graph_paths),
            community_ids=tuple(c.community_id for c in bundle.communities),
            retrieved_chunks=tuple(bundle.hits),
            filtered_out_chunks=bundle.filtered_out_chunks,
        )
