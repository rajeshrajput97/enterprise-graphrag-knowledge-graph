"""High-level GraphRAG pipeline coordinating ingestion, graph indexing, and hybrid Q&A."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .chunker import chunk_document
from .extractor import EntityRelationExtractor, OfflineRuleExtractor
from .graph_store import KnowledgeGraph
from .models import AnswerResult, Chunk, Document
from .retriever import HybridGraphRetriever
from .summarizer import CommunitySummarizer, OfflineCommunitySummarizer
from .synthesizer import AnswerSynthesizer, OfflineAnswerSynthesizer
from .vector_index import OfflineVectorIndex


class GraphRAGPipeline:
    """End-to-end reference enterprise GraphRAG pipeline."""

    def __init__(
        self,
        extractor: EntityRelationExtractor | None = None,
        summarizer: CommunitySummarizer | None = None,
        synthesizer: AnswerSynthesizer | None = None,
        max_chunk_chars: int = 420,
        overlap_sentences: int = 1,
    ) -> None:
        self.extractor = extractor or OfflineRuleExtractor()
        self.summarizer = summarizer or OfflineCommunitySummarizer()
        self.synthesizer = synthesizer or OfflineAnswerSynthesizer()
        self.max_chunk_chars = max_chunk_chars
        self.overlap_sentences = overlap_sentences

        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self.graph = KnowledgeGraph()
        self.vector_index = OfflineVectorIndex()
        self.retriever = HybridGraphRetriever(self.graph, self.vector_index, self.chunks)

    def ingest_documents(self, documents: list[Document]) -> dict[str, int]:
        """Chunk documents, extract entities/relations, build communities, and index vectors."""
        new_chunks: list[Chunk] = []
        for doc in documents:
            self.documents[doc.doc_id] = doc
            doc_chunks = chunk_document(
                doc,
                max_chars=self.max_chunk_chars,
                overlap_sentences=self.overlap_sentences,
            )
            for chunk in doc_chunks:
                self.chunks[chunk.chunk_id] = chunk
                new_chunks.append(chunk)
                extracted = self.extractor.extract(chunk)
                for ent in extracted.entities:
                    self.graph.upsert_entity(
                        name=ent.name,
                        entity_type=ent.entity_type,
                        chunk_id=chunk.chunk_id,
                    )
                for rel in extracted.relations:
                    self.graph.upsert_relationship(
                        source_name=rel.source,
                        relation_type=rel.relation_type,
                        target_name=rel.target,
                        chunk_id=chunk.chunk_id,
                        evidence=rel.evidence,
                    )

        self.vector_index.add_chunks(new_chunks)
        communities = self.graph.detect_communities()
        for comm in communities:
            comm.summary = self.summarizer.summarize(comm, self.graph)

        return self.stats()

    def ingest_jsonl(self, path: str | Path) -> dict[str, int]:
        """Load and ingest a JSONL corpus file."""
        docs: list[Document] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            docs.append(
                Document(
                    doc_id=raw["doc_id"],
                    title=raw["title"],
                    text=raw["text"],
                    source=raw.get("source", ""),
                    access_groups=tuple(raw.get("access_groups", ["public"])),
                    metadata=raw.get("metadata", {}),
                )
            )
        return self.ingest_documents(docs)

    def query(
        self,
        question: str,
        top_k: int = 5,
        max_hops: int = 2,
        user_groups: set[str] | None = None,
        mode: str | None = None,
    ) -> AnswerResult:
        bundle = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            max_hops=max_hops,
            user_groups=user_groups,
            mode=mode,
        )
        return self.synthesizer.synthesize(question, bundle, self.chunks)

    def stats(self) -> dict[str, int]:
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "entities": len(self.graph.entities),
            "relationships": len(self.graph.relationships),
            "communities": len(self.graph.communities),
        }

    def export_report(self, results: list[AnswerResult]) -> dict[str, Any]:
        return {
            "stats": self.stats(),
            "communities": [c.to_dict() for c in self.graph.communities.values()],
            "queries": [
                {
                    "query": r.query,
                    "mode": r.plan.mode,
                    "abstained": r.abstained,
                    "graph_paths": list(r.graph_paths),
                    "community_ids": list(r.community_ids),
                    "citations": [c.chunk_id for c in r.citations],
                    "filtered_out_chunks": r.filtered_out_chunks,
                    "answer": r.answer,
                }
                for r in results
            ],
        }
