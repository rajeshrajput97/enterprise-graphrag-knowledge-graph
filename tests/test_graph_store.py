from graphrag.graph_store import KnowledgeGraph, canonical_entity_id


def test_graph_deduplication_multihop_paths_and_roundtrip(tmp_path):
    graph = KnowledgeGraph()
    graph.upsert_entity("Enterprise Knowledge Assistant", "SERVICE", chunk_id="c1")
    graph.upsert_entity("AI Gateway Service", "SERVICE", chunk_id="c1")
    graph.upsert_entity("Azure OpenAI Service", "SERVICE", chunk_id="c2")
    graph.upsert_relationship(
        "Enterprise Knowledge Assistant",
        "DEPENDS_ON",
        "AI Gateway Service",
        chunk_id="c1",
    )
    graph.upsert_relationship(
        "AI Gateway Service",
        "DEPENDS_ON",
        "Azure OpenAI Service",
        chunk_id="c2",
    )

    src = canonical_entity_id("Enterprise Knowledge Assistant")
    tgt = canonical_entity_id("Azure OpenAI Service")
    paths = graph.find_paths(src, tgt, max_hops=3)
    assert len(paths) == 1
    assert paths[0].relations == ("DEPENDS_ON", "DEPENDS_ON")

    # ACL restriction blocking c2 should prevent finding the 2-hop path
    restricted_paths = graph.find_paths(src, tgt, max_hops=3, allowed_chunk_ids={"c1"})
    assert restricted_paths == []

    communities = graph.detect_communities()
    assert len(communities) >= 1

    out_file = tmp_path / "graph.json"
    graph.save_json(out_file)
    reloaded = KnowledgeGraph.from_dict(graph.to_dict())
    assert set(reloaded.entities.keys()) == set(graph.entities.keys())
    assert set(reloaded.relationships.keys()) == set(graph.relationships.keys())
    assert set(reloaded.communities.keys()) == set(graph.communities.keys())
