"""Community summarizer for global corpus-wide GraphRAG queries."""

from __future__ import annotations

from typing import Protocol

from .graph_store import KnowledgeGraph
from .models import Community


class CommunitySummarizer(Protocol):
    def summarize(self, community: Community, graph: KnowledgeGraph) -> str: ...


class OfflineCommunitySummarizer:
    """Deterministic community summarizer that synthesizes hubs, types, and dominant relations."""

    def summarize(self, community: Community, graph: KnowledgeGraph) -> str:
        hub_names = [
            f"{graph.entities[eid].name} ({graph.entities[eid].entity_type})"
            for eid in community.hub_entity_ids
            if eid in graph.entities
        ]
        member_names = [
            graph.entities[eid].name
            for eid in community.entity_ids
            if eid in graph.entities
        ]
        rels = ", ".join(community.dominant_relations) if community.dominant_relations else "CONNECTED"
        hubs_text = ", ".join(hub_names) if hub_names else "N/A"
        return (
            f"Cluster {community.community_id} covers {len(member_names)} entities "
            f"anchored by {hubs_text}. Key relationships: {rels}. "
            f"Entities: {', '.join(member_names[:8])}."
        )
