"""Domain models for the GraphRAG knowledge graph and retrieval pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """Source document ingested into the GraphRAG pipeline."""

    doc_id: str
    title: str
    text: str
    source: str = ""
    access_groups: tuple[str, ...] = ("public",)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """Deterministic text chunk with document provenance and ACL metadata."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str
    access_groups: tuple[str, ...] = ("public",)
    chunk_index: int = 0


@dataclass
class Entity:
    """Canonical node in the enterprise property knowledge graph."""

    entity_id: str
    name: str
    entity_type: str
    aliases: set[str] = field(default_factory=set)
    source_chunk_ids: set[str] = field(default_factory=set)
    mention_count: int = 1
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "entity_type": self.entity_type,
            "aliases": sorted(self.aliases),
            "source_chunk_ids": sorted(self.source_chunk_ids),
            "mention_count": self.mention_count,
            "attributes": dict(self.attributes),
        }


@dataclass
class Relationship:
    """Directed typed edge between two canonical entities."""

    source_id: str
    target_id: str
    relation_type: str
    weight: float = 1.0
    source_chunk_ids: set[str] = field(default_factory=set)
    evidence: list[str] = field(default_factory=list)

    @property
    def edge_key(self) -> tuple[str, str, str]:
        return (self.source_id, self.relation_type, self.target_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "weight": self.weight,
            "source_chunk_ids": sorted(self.source_chunk_ids),
            "evidence": list(self.evidence),
        }


@dataclass
class Community:
    """Cluster of strongly connected entities with a synthesized summary."""

    community_id: str
    entity_ids: list[str]
    hub_entity_ids: list[str]
    dominant_relations: list[str]
    source_chunk_ids: list[str]
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "community_id": self.community_id,
            "entity_ids": list(self.entity_ids),
            "hub_entity_ids": list(self.hub_entity_ids),
            "dominant_relations": list(self.dominant_relations),
            "source_chunk_ids": list(self.source_chunk_ids),
            "summary": self.summary,
        }


@dataclass(frozen=True)
class GraphPath:
    """Multi-hop path traversing entities and typed relationships."""

    entity_ids: tuple[str, ...]
    relations: tuple[str, ...]

    def format(self, entity_names: dict[str, str]) -> str:
        parts: list[str] = []
        for idx, eid in enumerate(self.entity_ids):
            parts.append(entity_names.get(eid, eid))
            if idx < len(self.relations):
                parts.append(f"-[{self.relations[idx]}]->")
        return " ".join(parts)


@dataclass(frozen=True)
class RetrievalHit:
    """Scored retrieval unit from vector, graph, or hybrid fusion."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    channel: str  # "vector", "graph", or "hybrid"


@dataclass(frozen=True)
class Citation:
    """Grounded provenance reference attached to an answer."""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    excerpt: str


@dataclass(frozen=True)
class QueryPlan:
    """Selected retrieval strategy for a user query."""

    mode: str  # "local", "global", or "hybrid"
    matched_entity_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class AnswerResult:
    """Final GraphRAG response with citations, graph traces, and diagnostics."""

    query: str
    plan: QueryPlan
    answer: str
    abstained: bool
    citations: tuple[Citation, ...]
    graph_paths: tuple[str, ...]
    community_ids: tuple[str, ...]
    retrieved_chunks: tuple[RetrievalHit, ...]
    filtered_out_chunks: int = 0
