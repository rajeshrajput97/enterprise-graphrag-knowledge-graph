"""In-memory enterprise property knowledge graph with traversal and community detection."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from .models import Community, Entity, GraphPath, Relationship


def canonical_entity_id(name: str) -> str:
    """Create a stable canonical node ID from an entity surface name."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "entity"


class KnowledgeGraph:
    """Directed property graph with entity deduplication, multi-hop BFS, and communities."""

    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self.relationships: dict[tuple[str, str, str], Relationship] = {}
        self._outgoing: dict[str, list[Relationship]] = defaultdict(list)
        self._incoming: dict[str, list[Relationship]] = defaultdict(list)
        self.communities: dict[str, Community] = {}

    def upsert_entity(
        self,
        name: str,
        entity_type: str,
        chunk_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Entity:
        entity_id = canonical_entity_id(name)
        existing = self.entities.get(entity_id)
        if existing is None:
            entity = Entity(
                entity_id=entity_id,
                name=name.strip(),
                entity_type=entity_type,
                aliases={name.strip()},
                source_chunk_ids={chunk_id} if chunk_id else set(),
                mention_count=1,
                attributes=dict(attributes or {}),
            )
            self.entities[entity_id] = entity
            return entity

        existing.aliases.add(name.strip())
        existing.mention_count += 1
        if existing.entity_type == "CONCEPT" and entity_type != "CONCEPT":
            existing.entity_type = entity_type
        if chunk_id:
            existing.source_chunk_ids.add(chunk_id)
        if attributes:
            existing.attributes.update(attributes)
        return existing

    def upsert_relationship(
        self,
        source_name: str,
        relation_type: str,
        target_name: str,
        chunk_id: str | None = None,
        evidence: str | None = None,
        weight: float = 1.0,
    ) -> Relationship:
        src = self.upsert_entity(source_name, "CONCEPT", chunk_id=chunk_id)
        tgt = self.upsert_entity(target_name, "CONCEPT", chunk_id=chunk_id)
        rel_type = relation_type.strip().upper()
        key = (src.entity_id, rel_type, tgt.entity_id)

        existing = self.relationships.get(key)
        if existing is None:
            rel = Relationship(
                source_id=src.entity_id,
                target_id=tgt.entity_id,
                relation_type=rel_type,
                weight=weight,
                source_chunk_ids={chunk_id} if chunk_id else set(),
                evidence=[evidence] if evidence else [],
            )
            self.relationships[key] = rel
            self._outgoing[src.entity_id].append(rel)
            self._incoming[tgt.entity_id].append(rel)
            return rel

        existing.weight += weight
        if chunk_id:
            existing.source_chunk_ids.add(chunk_id)
        if evidence and evidence not in existing.evidence:
            existing.evidence.append(evidence)
        return existing

    def degree(self, entity_id: str) -> int:
        return len(self._outgoing.get(entity_id, [])) + len(self._incoming.get(entity_id, []))

    def neighbors(self, entity_id: str) -> list[tuple[str, str, str]]:
        """Return (neighbor_id, relation_type, direction) tuples."""
        result: list[tuple[str, str, str]] = []
        for rel in self._outgoing.get(entity_id, []):
            result.append((rel.target_id, rel.relation_type, "out"))
        for rel in self._incoming.get(entity_id, []):
            result.append((rel.source_id, rel.relation_type, "in"))
        return result

    def get_ego_network(
        self,
        seed_ids: list[str],
        max_hops: int = 2,
        allowed_chunk_ids: set[str] | None = None,
    ) -> tuple[set[str], list[Relationship]]:
        """Expand k-hop neighborhood around seed entities, optionally restricted by ACL chunk IDs."""
        visited: set[str] = {eid for eid in seed_ids if eid in self.entities}
        frontier: deque[tuple[str, int]] = deque((eid, 0) for eid in visited)
        collected_edges: dict[tuple[str, str, str], Relationship] = {}

        while frontier:
            current, depth = frontier.popleft()
            if depth >= max_hops:
                continue
            for rel in self._outgoing.get(current, []) + self._incoming.get(current, []):
                if allowed_chunk_ids is not None and not (rel.source_chunk_ids & allowed_chunk_ids):
                    continue
                collected_edges[rel.edge_key] = rel
                nxt = rel.target_id if rel.source_id == current else rel.source_id
                if nxt not in visited:
                    visited.add(nxt)
                    frontier.append((nxt, depth + 1))

        return visited, list(collected_edges.values())

    def find_paths(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 3,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[GraphPath]:
        """Find shortest and near-shortest directed/undirected multi-hop paths between two entities."""
        if source_id not in self.entities or target_id not in self.entities:
            return []
        if source_id == target_id:
            return [GraphPath(entity_ids=(source_id,), relations=())]

        paths: list[GraphPath] = []
        queue: deque[tuple[str, tuple[str, ...], tuple[str, ...]]] = deque(
            [(source_id, (source_id,), ())]
        )

        while queue:
            node, visited_nodes, rels = queue.popleft()
            if len(rels) >= max_hops:
                continue

            for rel in self._outgoing.get(node, []):
                if allowed_chunk_ids is not None and not (rel.source_chunk_ids & allowed_chunk_ids):
                    continue
                nxt = rel.target_id
                if nxt in visited_nodes:
                    continue
                new_nodes = visited_nodes + (nxt,)
                new_rels = rels + (rel.relation_type,)
                if nxt == target_id:
                    paths.append(GraphPath(entity_ids=new_nodes, relations=new_rels))
                else:
                    queue.append((nxt, new_nodes, new_rels))

            for rel in self._incoming.get(node, []):
                if allowed_chunk_ids is not None and not (rel.source_chunk_ids & allowed_chunk_ids):
                    continue
                nxt = rel.source_id
                if nxt in visited_nodes:
                    continue
                new_nodes = visited_nodes + (nxt,)
                new_rels = rels + (f"REV_{rel.relation_type}",)
                if nxt == target_id:
                    paths.append(GraphPath(entity_ids=new_nodes, relations=new_rels))
                else:
                    queue.append((nxt, new_nodes, new_rels))

        paths.sort(key=lambda p: len(p.relations))
        return paths

    def detect_communities(self, max_iterations: int = 12) -> list[Community]:
        """Deterministic label-propagation community detection over undirected adjacency."""
        labels: dict[str, str] = {eid: eid for eid in sorted(self.entities)}

        for _ in range(max_iterations):
            changed = False
            for eid in sorted(self.entities):
                neighbor_weights: Counter[str] = Counter()
                for rel in self._outgoing.get(eid, []):
                    neighbor_weights[labels[rel.target_id]] += rel.weight
                for rel in self._incoming.get(eid, []):
                    neighbor_weights[labels[rel.source_id]] += rel.weight
                if not neighbor_weights:
                    continue
                # Deterministic tie-breaking: highest weight, then lexicographically smallest label
                best_label = min(
                    neighbor_weights.keys(),
                    key=lambda lbl: (-neighbor_weights[lbl], lbl),
                )
                if best_label != labels[eid]:
                    labels[eid] = best_label
                    changed = True
            if not changed:
                break

        grouped: dict[str, list[str]] = defaultdict(list)
        for eid, lbl in labels.items():
            grouped[lbl].append(eid)

        communities: list[Community] = []
        self.communities.clear()

        sorted_groups = sorted(
            grouped.values(), key=lambda members: (-len(members), sorted(members)[0])
        )
        for idx, member_ids in enumerate(sorted_groups, start=1):
            member_set = set(member_ids)
            hubs = sorted(member_ids, key=lambda eid: (-self.degree(eid), eid))[:3]
            rel_counts: Counter[str] = Counter()
            chunk_ids: set[str] = set()

            for eid in member_ids:
                chunk_ids.update(self.entities[eid].source_chunk_ids)
                for rel in self._outgoing.get(eid, []):
                    if rel.target_id in member_set:
                        rel_counts[rel.relation_type] += 1
                        chunk_ids.update(rel.source_chunk_ids)

            community = Community(
                community_id=f"community-{idx}",
                entity_ids=sorted(member_ids),
                hub_entity_ids=hubs,
                dominant_relations=[r for r, _ in rel_counts.most_common(4)],
                source_chunk_ids=sorted(chunk_ids),
            )
            self.communities[community.community_id] = community
            communities.append(community)

        return communities

    def entity_name_map(self) -> dict[str, str]:
        return {eid: entity.name for eid, entity in self.entities.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "entities": [e.to_dict() for e in sorted(self.entities.values(), key=lambda x: x.entity_id)],
            "relationships": [
                r.to_dict()
                for r in sorted(self.relationships.values(), key=lambda x: x.edge_key)
            ],
            "communities": [
                c.to_dict()
                for c in sorted(self.communities.values(), key=lambda x: x.community_id)
            ],
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "KnowledgeGraph":
        graph = cls()
        for item in payload.get("entities", []):
            entity = Entity(
                entity_id=item["entity_id"],
                name=item["name"],
                entity_type=item["entity_type"],
                aliases=set(item.get("aliases", [])),
                source_chunk_ids=set(item.get("source_chunk_ids", [])),
                mention_count=item.get("mention_count", 1),
                attributes=dict(item.get("attributes", {})),
            )
            graph.entities[entity.entity_id] = entity

        for item in payload.get("relationships", []):
            rel = Relationship(
                source_id=item["source_id"],
                target_id=item["target_id"],
                relation_type=item["relation_type"],
                weight=item.get("weight", 1.0),
                source_chunk_ids=set(item.get("source_chunk_ids", [])),
                evidence=list(item.get("evidence", [])),
            )
            graph.relationships[rel.edge_key] = rel
            graph._outgoing[rel.source_id].append(rel)
            graph._incoming[rel.target_id].append(rel)

        for item in payload.get("communities", []):
            community = Community(
                community_id=item["community_id"],
                entity_ids=list(item["entity_ids"]),
                hub_entity_ids=list(item["hub_entity_ids"]),
                dominant_relations=list(item["dominant_relations"]),
                source_chunk_ids=list(item["source_chunk_ids"]),
                summary=item.get("summary", ""),
            )
            graph.communities[community.community_id] = community

        return graph
