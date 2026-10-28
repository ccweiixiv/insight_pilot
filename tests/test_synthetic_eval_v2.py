import json
from pathlib import Path

from scripts.generate_eval_data_v2 import build, write_bundle
from scripts.run_evals import load_suite, score_case

SUITE = Path("evals/fixtures/synthetic-v2")


def test_v2_bundle_has_matching_specs_hashes_and_all_tool_families():
    cases, metadata, tolerance = load_suite(SUITE)
    assert len(cases) == 8
    assert len(metadata) == 9
    assert tolerance == {"absolute": 1e-6, "relative": 1e-6}
    required = {tool for case in cases for tool in case["evaluation"].get("required_tools", [])}
    assert {"union", "aggregate", "broadcast", "derive", "cast", "date", "window",
            "sort", "join", "filter", "bin", "reshape", "assert"} <= required


def test_v2_generator_matches_reviewed_bundle(tmp_path):
    generated = tmp_path / "synthetic-v2"
    write_bundle(generated)
    for filename in ("metadata.json", "evaluation_specs.json", "golden_cases.json", "manifest.json"):
        assert json.loads((generated / filename).read_text()) == json.loads((SUITE / filename).read_text())
    assert (generated / "README.md").read_text() == (SUITE / "README.md").read_text()


def test_v2_financial_golden_values_cover_year_boundary_and_ytd_conversion():
    _, _, cases, _ = build()
    financial = next(case for case in cases if case["id"] == "quarterly_ytd_to_qoq")
    rows = financial["expected_table"]
    assert [row["quarterly_revenue"] for row in rows] == [86.2, 95.6, 103.6, 108.1, 111, 70.8, 179.2]
    assert rows[4]["revenue_qoq_percent"] == (111 / 108.1 - 1) * 100


def test_v2_scorer_accepts_equivalent_dag_and_table_rows():
    cases, _, tolerance = load_suite(SUITE)
    case = next(item for item in cases if item["id"] == "union_region_totals")
    workflow = {
        "workflow_version": 2,
        "steps": [
            {"id": "combined", "tool": "union", "inputs": ["north", "south"], "parameters": {}},
            {"id": "totals", "tool": "aggregate", "inputs": ["combined"], "parameters": {}},
        ],
        "outputs": [{"source": "totals", "chart_type": "bar", "x": "region", "y": "total_amount"}],
    }
    run = {"status": "completed", "plan": {"workflow": workflow},
           "result": {"charts": [{"table": list(reversed(case["expected_table"]))}]}}
    trace = [
        {"id": 1, "stage": "confirmation", "status": "approved", "payload": {}},
        {"id": 2, "stage": "tool:aggregate", "status": "completed", "payload": {}},
    ]
    score = score_case(case, run, trace, tolerance)
    assert score["passed"]


def test_v2_scorer_requires_duplicate_output_types():
    cases, _, tolerance = load_suite(SUITE)
    case = next(item for item in cases if item["id"] == "quarterly_ytd_to_qoq")
    workflow = {
        "workflow_version": 2,
        "steps": [{"tool": tool} for tool in case["evaluation"]["required_tools"]],
        "outputs": [
            {"chart_type": "line"},
            {"chart_type": "table"},
        ],
    }
    score = score_case(
        case,
        {"status": "completed", "plan": {"workflow": workflow}, "result": {"charts": []}},
        [],
        tolerance,
    )
    assert score["scores"]["contract"] < 1
    assert "line 輸出至少需要 2 個，實際 1 個" in score["failures"]
