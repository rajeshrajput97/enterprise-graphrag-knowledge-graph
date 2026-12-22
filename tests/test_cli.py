import json

from graphrag.cli import main


def test_cli_demo_generates_expected_reports(tmp_path):
    out_dir = tmp_path / "reports"
    exit_code = main(["demo", "--out", str(out_dir)])
    assert exit_code == 0

    graph_json = json.loads((out_dir / "knowledge_graph.json").read_text(encoding="utf-8"))
    report_json = json.loads((out_dir / "graphrag_report.json").read_text(encoding="utf-8"))
    report_md = (out_dir / "graphrag_report.md").read_text(encoding="utf-8")

    assert len(graph_json["entities"]) >= 10
    assert len(graph_json["relationships"]) >= 10
    assert report_json["stats"]["documents"] == 6
    assert len(report_json["queries"]) == 4
    assert "Enterprise GraphRAG Demo Report" in report_md


def test_cli_query_command(capsys):
    exit_code = main(
        [
            "query",
            "What mitigates Regional Throttling Incident?",
            "--groups",
            "engineering,sre",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Multi-Region Failover Playbook" in captured.out
