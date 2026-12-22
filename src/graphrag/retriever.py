"""Hybrid GraphRAG retriever: RBAC pre-filtering, entity linking, local/global routing, RRF fusion."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from .graph_store import KnowledgeGraph
from .models import Chunk, Community, QueryPlan, RetrievalHit
from .vector_index import OfflineVectorIndex, tokenize

_GLOBAL_HINTS = (
    "themes",
    "overall",
    "across the",
    "across our",
    "summarize",
    "summary",
    "overview",
    "all policies",
    "main risks",
    "landscape",
)


@dataclass(frozen=True)
class RetrievalBundle:
    plan: QueryPlan
    hits: list[RetrievalHit]
    graph_paths: list[str]
    communities: list[Community]
    filtered_out_chunks: int


class HybridGraphRetriever:
    """Combines vector similarity with property-graph neighborhood & community retrieval."""

    def __init__(
        self,
        graph: KnowledgeGraph,
        vector_index: OfflineVectorIndex,
        chunks: dict[str, Chunk],
    ) -> None:
        self.graph = graph
        self.vector_index = vector_index
        self.chunks = chunks

    def allowed_chunks_for(self, user_groups: set[str] | None) -> tuple[set[str], int]:
        """Compute ACL-permitted chunk IDs before retrieval (zero unauthorized leakage)."""
        if user_groups is None:
            return set(self.chunks.keys()), 0
        normalized = {g.strip().lower() for g in user_groups if g.strip()}
        allowed: set[str] = set()
        for chunk_id, chunk in self.chunks.items():
            chunk_groups = {g.strip().lower() for g in chunk.access_groups}
            if "public" in chunk_groups or (chunk_groups & normalized):
                allowed.add(chunk_id)
        filtered_out = len(self.chunks) - len(allowed)
        return allowed, filtered_out

    def link_entities(self, query: str, allowed_chunk_ids: set[str]) -> list[str]:
        """Match canonical graph entities mentioned in the query (respecting ACLs)."""
        q_lower = query.lower()
        q_tokens = set(tokenize(query))
        scored: list[tuple[float, str]] = []

        for eid, entity in self.graph.entities.items():
            if not (entity.source_chunk_ids & allowed_chunk_ids):
                continue
            name_lower = entity.name.lower()
            if name_lower in q_lower:
                scored.append((10.0 + len(name_lower) * 0.05, eid))
                continue
            entity_tokens = set(tokenize(entity.name))
            if not entity_tokens:
                continue
            overlap = len(q_tokens & entity_tokens)
            if overlap >= 2 or (overlap == 1 and len(entity_tokens) == 1):
                ratio = overlap / len(entity_tokens)
                if ratio >= 0.5:
                    scored.append((ratio * 5.0, eid))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [eid for _, eid in scored[:5]]

    def plan_query(
        self,
        query: str,
        matched_entity_ids: list[str],
        force_mode: str | None = None,
    ) -> QueryPlan:
        if force_mode in {"local", "global", "hybrid"}:
            return QueryPlan(
                mode=force_mode,
                matched_entity_ids=tuple(matched_entity_ids),
                reason=f"Caller explicitly requested {force_mode} mode.",
            )

        q_lower = query.lower()
        is_global = any(hint in q_lower for hint in _GLOBAL_HINTS)

        if is_global and not matched_entity_ids:
            return QueryPlan(
                mode="global",
                matched_entity_ids=(),
                reason="Corpus-wide thematic query with no specific seed entity; using community summaries.",
            )
        if matched_entity_ids and not is_global:
            return QueryPlan(
                mode="local",
                matched_entity_ids=tuple(matched_entity_ids),
                reason=f"Linked {len(matched_entity_ids)} seed entity/entities; using ego-network + multi-hop + vector fusion.",
            )
        return QueryPlan(
            mode="hybrid",
            matched_entity_ids=tuple(matched_entity_ids),
            reason="Combining community context, graph expansion, and vector search.",
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        max_hops: int = 2,
        user_groups: set[str] | None = None,
        mode: str | None = None,
    ) -> RetrievalBundle:
        allowed_chunk_ids, filtered_out = self.allowed_chunks_for(user_groups)
        matched_entities = self.link_entities(query, allowed_chunk_ids)
        plan = self.plan_query(query, matched_entities, force_mode=mode)

        vector_hits = self.vector_index.search(
            query=query, top_k=top_k * 2, allowed_chunk_ids=allowed_chunk_ids
        )

        graph_chunk_scores: dict[str, float] = defaultdict(float)
        formatted_paths: list[str] = []
        selected_communities: list[Community] = []
        entity_names = self.graph.entity_name_map()

        if plan.mode in {"local", "hybrid"} and matched_entities:
            ego_nodes, ego_edges = self.graph.get_ego_network(
                matched_entities, max_hops=max_hops, allowed_chunk_ids=allowed_chunk_ids
            )
            for edge in ego_edges:
                for cid in edge.source_chunk_ids & allowed_chunk_ids:
                    graph_chunk_scores[cid] += edge.weight
            for nid in ego_nodes:
                for cid in self.graph.entities[nid].source_chunk_ids & allowed_chunk_ids:
                    graph_chunk_scores[cid] += 0.5

            if len(matched_entities) >= 2:
                for idx in range(len(matched_entities) - 1):
                    paths = self.graph.find_paths(
                        matched_entities[idx],
                        matched_entities[idx + 1],
                        max_hops=max_hops + 1,
                        allowed_chunk_ids=allowed_chunk_ids,
                    )
                    for path in paths[:2]:
                        formatted_paths.append(path.format(entity_names))
            elif ego_edges:
                seed_set = set(matched_entities)
                ranked_edges = sorted(
                    ego_edges,
                    key=lambda e: (
                        0 if (e.source_id in seed_set or e.target_id in seed_set) else 1,
                        -e.weight,
                        e.edge_key,
                    ),
                )
                for edge in ranked_edges[:4]:
                    src_n = entity_names.get(edge.source_id, edge.source_id)
                    tgt_n = entity_names.get(edge.target_id, edge.target_id)
                    formatted_paths.append(f"{src_n} -[{edge.relation_type}]-> {tgt_n}")

        if plan.mode in {"global", "hybrid"}:
            q_tokens = set(tokenize(query))
            scored_comms: list[tuple[float, Community]] = []
            for comm in self.graph.communities.values():
                visible_chunks = [cid for cid in comm.source_chunk_ids if cid in allowed_chunk_ids]
                if not visible_chunks:
                    continue
                comm_tokens = set(tokenize(comm.summary))
                overlap = len(q_tokens & comm_tokens)
                if plan.mode != "global" and overlap == 0:
                    continue
                score = overlap + 0.1 * len(comm.entity_ids)
                scored_comms.append((score, comm))
            scored_comms.sort(key=lambda item: (-item[0], item[1].community_id))
            selected_communities = [comm for _, comm in scored_comms[:3]]
            for rank, comm in enumerate(selected_communities, start=1):
                for cid in comm.source_chunk_ids:
                    if cid in allowed_chunk_ids:
                        graph_chunk_scores[cid] += 1.0 / rank

        # Reciprocal Rank Fusion (RRF) between vector channel and graph channel
        rrf_k = 60.0
        fused_scores: dict[str, float] = defaultdict(float)
        channels_seen: dict[str, set[str]] = defaultdict(set)

        for rank, hit in enumerate(vector_hits, start=1):
            fused_scores[hit.chunk_id] += 1.0 / (rrf_k + rank)
            channels_seen[hit.chunk_id].add("vector")

        ranked_graph_chunks = sorted(
            graph_chunk_scores.items(), key=lambda item: (-item[1], item[0])
        )
        for rank, (cid, _) in enumerate(ranked_graph_chunks[: top_k * 2], start=1):
            fused_scores[cid] += 1.0 / (rrf_k + rank)
            channels_seen[cid].add("graph")

        final_hits: list[RetrievalHit] = []
        for cid, score in sorted(fused_scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]:
            chunk = self.chunks[cid]
            ch_set = channels_seen[cid]
            channel = "hybrid" if len(ch_set) > 1 else next(iter(ch_set))
            final_hits.append(
                RetrievalHit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    text=chunk.text,
                    score=round(score, 5),
                    channel=channel,
                )
            )

        # Deduplicate formatted paths while preserving order
        dedup_paths = list(dict.fromkeys(formatted_paths))
        return RetrievalBundle(
            plan=plan,
            hits=final_hits,
            graph_paths=dedup_paths,
            communities=selected_communities,
            filtered_out_chunks=filtered_out,
        )
