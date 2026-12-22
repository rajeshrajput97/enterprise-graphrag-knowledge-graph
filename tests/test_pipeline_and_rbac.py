from pathlib import Path

from graphrag.pipeline import GraphRAGPipeline

CORPUS = Path(__file__).resolve().parents[1] / "data" / "sample_corpus.jsonl"


def _build_pipeline() -> GraphRAGPipeline:
    pipeline = GraphRAGPipeline()
    pipeline.ingest_jsonl(CORPUS)
    return pipeline


def test_local_multihop_query_returns_graph_paths_and_citations():
    pipeline = _build_pipeline()
    result = pipeline.query(
        "How does Enterprise Knowledge Assistant connect to Azure OpenAI Service?",
        user_groups={"engineering", "architecture"},
    )
    assert not result.abstained
    assert result.plan.mode == "local"
    assert len(result.citations) >= 1
    assert any("AI Gateway Service" in path for path in result.graph_paths)


def test_global_query_uses_community_summaries():
    pipeline = _build_pipeline()
    result = pipeline.query(
        "Summarize the main governance and dependency themes across our platform.",
        user_groups={"engineering", "architecture", "security", "compliance"},
    )
    assert not result.abstained
    assert result.plan.mode in {"global", "hybrid"}
    assert len(result.community_ids) >= 1
    assert "Community themes:" in result.answer


def test_rbac_blocks_restricted_deal_room_for_unauthorized_group():
    pipeline = _build_pipeline()
    unauthorized = pipeline.query(
        "What is Project Aurora Deal Analyzer?",
        user_groups={"engineering"},
    )
    assert unauthorized.abstained
    assert unauthorized.filtered_out_chunks >= 1
    assert "Project Aurora" not in unauthorized.answer
    assert unauthorized.citations == ()

    authorized = pipeline.query(
        "What is Project Aurora Deal Analyzer governed by?",
        user_groups={"executive"},
    )
    assert not authorized.abstained
    assert any(c.doc_id == "doc-fin-06" for c in authorized.citations)
    assert "Confidential Deal Room Policy" in authorized.answer


def test_abstains_when_no_authorized_evidence_matches():
    pipeline = _build_pipeline()
    result = pipeline.query(
        "Explain the quantum satellite propulsion subsystem.",
        user_groups={"engineering"},
    )
    assert result.abstained
    assert result.citations == ()
