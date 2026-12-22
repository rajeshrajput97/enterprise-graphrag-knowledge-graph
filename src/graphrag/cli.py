"""CLI for running the offline Enterprise GraphRAG demo and ad-hoc queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import GraphRAGPipeline

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "data" / "sample_corpus.jsonl"


def run_demo(corpus_path: Path, out_dir: Path) -> dict[str, object]:
    pipeline = GraphRAGPipeline()
    stats = pipeline.ingest_jsonl(corpus_path)

    demo_queries = [
        (
            "How does Enterprise Knowledge Assistant connect to Azure OpenAI Service and Key Vault Secrets Store?",
            {"engineering", "architecture"},
            None,
        ),
        (
            "What mitigates Regional Throttling Incident and how did it impact Enterprise Knowledge Assistant?",
            {"engineering", "sre"},
            None,
        ),
        (
            "Summarize the main governance and dependency themes across our AI platform.",
            {"engineering", "architecture", "security", "compliance"},
            "global",
        ),
        (
            "What is Project Aurora Deal Analyzer?",
            {"engineering"},
            None,
        ),
    ]

    results = [
        pipeline.query(q, user_groups=groups, mode=mode) for q, groups, mode in demo_queries
    ]
    report = pipeline.export_report(results)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "knowledge_graph.json").write_text(
        json.dumps(pipeline.graph.to_dict(), indent=2), encoding="utf-8"
    )
    (out_dir / "graphrag_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Enterprise GraphRAG Demo Report",
        "",
        "## Corpus & Graph Stats",
        "",
        f"- Documents: {stats['documents']}",
        f"- Chunks: {stats['chunks']}",
        f"- Entities: {stats['entities']}",
        f"- Relationships: {stats['relationships']}",
        f"- Communities: {stats['communities']}",
        "",
        "## Query Results",
        "",
    ]
    for r in results:
        md_lines.extend(
            [
                f"### {r.query}",
                f"- **Mode:** {r.plan.mode}",
                f"- **Abstained:** {r.abstained}",
                f"- **Citations:** {', '.join(c.chunk_id for c in r.citations) or 'None'}",
                f"- **Graph paths:** {'; '.join(r.graph_paths) or 'None'}",
                "",
                r.answer,
                "",
            ]
        )

    (out_dir / "graphrag_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enterprise GraphRAG Knowledge Graph CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run the offline GraphRAG demo and write reports")
    demo_cmd.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    demo_cmd.add_argument("--out", type=Path, default=Path("reports"))

    query_cmd = sub.add_parser("query", help="Run a single query against a JSONL corpus")
    query_cmd.add_argument("question", type=str)
    query_cmd.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    query_cmd.add_argument("--groups", type=str, default="engineering,architecture,security")
    query_cmd.add_argument("--mode", choices=["local", "global", "hybrid"], default=None)

    args = parser.parse_args(argv)

    if args.command == "demo":
        report = run_demo(args.corpus, args.out)
        print(json.dumps(report["stats"], indent=2))
        return 0

    if args.command == "query":
        pipeline = GraphRAGPipeline()
        pipeline.ingest_jsonl(args.corpus)
        groups = {g.strip() for g in args.groups.split(",") if g.strip()}
        result = pipeline.query(args.question, user_groups=groups, mode=args.mode)
        print(result.answer)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
