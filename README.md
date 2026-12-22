# Enterprise GraphRAG Knowledge Graph

[![CI](https://github.com/rajeshrajput97/enterprise-graphrag-knowledge-graph/actions/workflows/ci.yml/badge.svg)](https://github.com/rajeshrajput97/enterprise-graphrag-knowledge-graph/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Reference / sample solution** demonstrating an enterprise GraphRAG architecture (hybrid property knowledge graph + vector retrieval + community summaries + RBAC pre-filtering). All sample documents in `data/sample_corpus.jsonl` are synthetic architecture data so the entire pipeline and test suite run offline without API keys.

---

## 1. Business Problem

Standard vector-only RAG performs well when the answer sits inside a single semantically similar chunk, but it breaks down on two common enterprise architecture and governance questions:

1. **Multi-hop relational reasoning** — *"How did a regional throttling incident on Azure OpenAI impact downstream customer-facing assistants, and which team owns the mitigation?"* No single chunk contains the full chain; the answer requires traversing `Incident -> Service -> Gateway -> Assistant` and `Playbook -> Team`.
2. **Global corpus-wide synthesis** — *"Summarize the main governance, security, and dependency themes across our AI platform."* Top-`k` vector search only retrieves a narrow slice of chunks and misses cross-cutting clusters.
3. **Access-control enforcement (RBAC)** — Restricted documents (such as M&A or legal deal rooms) must never leak into retrieved chunks, graph traversals, or community summaries for unauthorized users.

This reference implementation addresses all three with a modular, testable GraphRAG pipeline that runs deterministically offline and exposes clean interfaces for live LLM extraction and synthesis.

---

## 2. Solution Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Offline / Batch Indexing Path"]
        D["Enterprise Docs (JSONL + ACLs)"] --> C["Sentence-Aware Chunker<br/>(Provenance + Access Groups)"]
        C --> E["Entity & Relation Extractor<br/>(OfflineRuleExtractor / OpenAIExtractor)"]
        C --> V["Vector Index<br/>(TF-IDF Cosine / Embedding Store)"]
        E --> G["Property Knowledge Graph<br/>(Canonical Entities + Weighted Edges)"]
        G --> CD["Community Detection<br/>(Label Propagation)"]
        CD --> CS["Community Summarizer<br/>(Thematic Cluster Digests)"]
    end

    subgraph Query["Online Query & Retrieval Path"]
        U["User Query + User Groups"] --> ACL["RBAC Pre-Filter<br/>(Allowed Chunk IDs)"]
        ACL --> QP["Query Planner<br/>(Local / Global / Hybrid)"]
        QP -->|Local| EL["Entity Linking +<br/>k-Hop Ego Network & BFS Paths"]
        QP -->|Global| CR["Community Summary Ranking"]
        ACL --> VS["ACL-Filtered Vector Search"]
        EL --> RRF["Reciprocal Rank Fusion (RRF)"]
        CR --> RRF
        VS --> RRF
        RRF --> SYN["Grounded Answer Synthesizer<br/>(Inline Citations + Explicit Abstention)"]
    end

    V -.-> VS
    G -.-> EL
    CS -.-> CR
```

---

## 3. Key Design Decisions

| Decision | Choice in This Reference | Rationale & Trade-offs |
| --- | --- | --- |
| **Graph model** | Directed **property graph** with canonicalized entity IDs and edge provenance (`source_chunk_ids`) | Simpler to query for multi-hop operational dependencies than RDF/SPARQL; maps directly to Neo4j, Azure Cosmos DB (Gremlin), or Amazon Neptune. |
| **Hybrid retrieval fusion** | **Reciprocal Rank Fusion (RRF)** combining vector hits and graph-derived chunk scores | Score scales differ between cosine similarity and graph weights; RRF is rank-based, parameter-light, and avoids fragile score calibration. |
| **Query routing** | Rule-based **Query Planner** (`local`, `global`, `hybrid`) | Local queries benefit from entity linking + multi-hop BFS; thematic queries benefit from pre-computed community summaries instead of scanning every chunk. |
| **RBAC enforcement** | **Pre-filtering** allowed `chunk_id`s before vector search, ego-network expansion, path finding, and community selection | Post-filtering risks leaking restricted entities via graph edges or summaries. Every node and edge retains `source_chunk_ids` so traversal respects document ACLs. |
| **Offline parity** | Deterministic `OfflineRuleExtractor`, `OfflineVectorIndex`, `OfflineCommunitySummarizer`, and `OfflineAnswerSynthesizer` | Enables fast, reproducible CI tests without external API keys or network calls, while preserving clean Python `Protocol` interfaces for live LLM/embedding adapters. |
| **Groundedness** | Explicit **abstention** when no authorized evidence is found; inline `[chunk_id]` citations | Prevents hallucinated answers on out-of-scope or unauthorized queries. |

---

## 4. Security & Governance Notes

- **Document-level RBAC / ACLs:** Every ingested document carries `access_groups`. Retrieval checks `user_groups` before entity linking, vector scoring, graph traversal, and community selection. In the demo, an `engineering` user asking about `Project Aurora Deal Analyzer` (restricted to `executive` and `legal`) receives an explicit abstention with zero leaked context.
- **No secrets in code or logs:** The optional `OpenAIExtractor` reads `OPENAI_API_KEY` strictly from the environment and never logs credentials.
- **Prompt-injection boundary:** Retrieved chunks are treated as untrusted evidence for citation rather than executable instructions; in production, pair this layer with an input/output guardrail gateway (for example, PII redaction and prompt-injection screening).
- **Provenance & auditability:** Every entity, relationship, and final answer links back to `doc_id` and `chunk_id`, supporting compliance reviews and root-cause debugging.

---

## 5. Cost & Scaling Notes

- **Indexing vs. query cost:** GraphRAG shifts LLM spend from query time to indexing time (entity/relation extraction and community summarization). To control indexing cost at enterprise scale:
  - Use a small, fast model (e.g., `gpt-4o-mini`) for chunk extraction and reserve larger reasoning models for complex synthesis.
  - Perform **incremental ingestion** by hashing document content so only changed documents are re-chunked and re-extracted.
  - Re-run community detection on a scheduled cadence (e.g., nightly) rather than on every single document write.
- **Scaling to production infrastructure:**
  - **Graph store:** Replace the in-memory `KnowledgeGraph` with Neo4j, Azure Cosmos DB (Gremlin API), or Amazon Neptune.
  - **Vector + lexical search:** Replace `OfflineVectorIndex` with Azure AI Search, OpenSearch, or PostgreSQL + `pgvector` using native security filter expressions on `access_groups`.
  - **Orchestration:** Run batch extraction and community summarization on Databricks, Azure Container Apps Jobs, or AWS Batch, and serve online queries behind a stateless FastAPI service with response caching.

---

## 6. Quickstart

### Prerequisites
- Python 3.10+

### Install & Run Tests
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

### Run the Offline Demo
```bash
PYTHONPATH=src python -m graphrag.cli demo --out reports
```
This ingests `data/sample_corpus.jsonl`, builds the property knowledge graph and communities, runs local, multi-hop, global, and RBAC-restricted queries, and writes:
- `reports/knowledge_graph.json` — serialized entities, relationships, and communities
- `reports/graphrag_report.json` — structured query results and citations
- `reports/graphrag_report.md` — human-readable summary report

### Run an Ad-Hoc Query
```bash
PYTHONPATH=src python -m graphrag.cli query \
  "How does Enterprise Knowledge Assistant connect to Azure OpenAI Service?" \
  --groups engineering,architecture
```

### Optional Live LLM Extraction
Set `OPENAI_API_KEY` and pass `OpenAIExtractor()` into `GraphRAGPipeline(extractor=OpenAIExtractor())` to replace the deterministic offline extractor with live model-based extraction.

---

## 7. Project Structure

```text
.
├── .github/workflows/ci.yml        # GitHub Actions pytest + offline demo CI
├── data/
│   └── sample_corpus.jsonl         # Synthetic enterprise architecture & governance corpus
├── src/graphrag/
│   ├── chunker.py                  # Sentence-aware chunker with provenance & ACLs
│   ├── cli.py                      # Offline demo & query CLI
│   ├── extractor.py                # OfflineRuleExtractor + optional OpenAIExtractor
│   ├── graph_store.py              # Property graph, BFS multi-hop paths, label propagation
│   ├── models.py                   # Core domain dataclasses
│   ├── pipeline.py                 # End-to-end GraphRAGPipeline facade
│   ├── retriever.py                # RBAC pre-filtering, entity linking, local/global/RRF
│   ├── summarizer.py               # Community summarizer
│   ├── synthesizer.py              # Grounded citation synthesizer with abstention
│   └── vector_index.py             # Offline TF-IDF cosine vector index
├── tests/                          # Unit and end-to-end pytest suite
├── LICENSE                         # MIT License (Rajesh Kumar Rajput)
├── pyproject.toml
└── requirements.txt
```
