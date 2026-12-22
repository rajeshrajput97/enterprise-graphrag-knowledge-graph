import pytest

from graphrag.chunker import chunk_document
from graphrag.extractor import OfflineRuleExtractor
from graphrag.models import Chunk, Document


def test_chunk_document_splits_with_overlap_and_preserves_acl():
    doc = Document(
        doc_id="doc-1",
        title="Test Architecture",
        source="arch.md",
        access_groups=("engineering", "security"),
        text=(
            "First sentence describes the gateway service in detail for testing. "
            "Second sentence describes the downstream vector search index. "
            "Third sentence describes the compliance baseline controls."
        ),
    )
    chunks = chunk_document(doc, max_chars=90, overlap_sentences=1)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "doc-1#c0"
    assert chunks[0].access_groups == ("engineering", "security")
    assert chunks[1].chunk_index == 1


def test_chunk_document_rejects_invalid_params():
    doc = Document(doc_id="d", title="t", text="Hello world.")
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=0)
    with pytest.raises(ValueError):
        chunk_document(doc, overlap_sentences=-1)


def test_offline_extractor_extracts_entities_and_compound_relations():
    chunk = Chunk(
        chunk_id="doc-1#c0",
        doc_id="doc-1",
        title="Gateway",
        source="gateway.md",
        text=(
            "AI Gateway Service is owned by Platform Engineering Team and hosted in Azure East US. "
            "AI Gateway Service depends on Azure OpenAI Service and Key Vault Secrets Store."
        ),
    )
    result = OfflineRuleExtractor().extract(chunk)
    entity_types = {e.name: e.entity_type for e in result.entities}
    assert entity_types["AI Gateway Service"] == "SERVICE"
    assert entity_types["Platform Engineering Team"] == "TEAM"
    assert entity_types["Azure East US"] == "REGION"

    triples = {(r.source, r.relation_type, r.target) for r in result.relations}
    assert ("AI Gateway Service", "OWNED_BY", "Platform Engineering Team") in triples
    assert ("AI Gateway Service", "HOSTED_IN", "Azure East US") in triples
    assert ("AI Gateway Service", "DEPENDS_ON", "Azure OpenAI Service") in triples
    assert ("AI Gateway Service", "DEPENDS_ON", "Key Vault Secrets Store") in triples
