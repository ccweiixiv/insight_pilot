import json
from pathlib import Path

import pytest

from scripts.generate_eval_data_v3 import SOURCE_HASHES, build, write_bundle
from scripts.run_evals import load_suite

SUITE = Path("evals/fixtures/synthetic-v3")


def test_v3_bundle_has_six_public_sources_and_sixteen_cases():
    cases, metadata, tolerance = load_suite(SUITE)
    assert len(cases) == 16
    assert len(metadata) == 15
    assert tolerance == {"absolute": 1e-6, "relative": 1e-6}
    real = [case for case in cases if case["id"].startswith("real_")]
    assert len(real) == 8
    source_urls = {item.get("source_url") for item in metadata.values() if item.get("source_url")}
    assert len(source_urls) == 6
    assert all(item.get("license") and item.get("source_sha256")
               for item in metadata.values() if item.get("source_url"))


def test_v3_generator_matches_reviewed_bundle(tmp_path):
    generated = tmp_path / "synthetic-v3"
    write_bundle(generated)
    for filename in ("metadata.json", "evaluation_specs.json", "golden_cases.json", "manifest.json"):
        assert json.loads((generated / filename).read_text()) == json.loads((SUITE / filename).read_text())
    assert (generated / "README.md").read_text() == (SUITE / "README.md").read_text()
    for csv_path in SUITE.glob("*.csv"):
        assert (generated / csv_path.name).read_bytes() == csv_path.read_bytes()


def test_v3_manifest_records_reviewed_source_archive_hashes():
    manifest = json.loads((SUITE / "manifest.json").read_text())
    assert manifest["generator_version"] == 3
    assert manifest["synthetic"] is False
    assert manifest["source_archives"] == SOURCE_HASHES
    assert manifest["snapshot_date"] == "2026-10-28"


def test_v3_real_golden_values_cover_dirty_and_temporal_semantics():
    tables, _, cases, _ = build()
    by_id = {case["id"]: case for case in cases}

    retail = by_id["real_retail_country_net_revenue"]["expected_table"]
    france = next(row for row in retail if row["country"] == "France")
    assert france["net_revenue_gbp"] == pytest.approx(211.95)
    assert any(row["customer_id"] is None for row in tables["uci_online_retail_slice.csv"])

    bike = by_id["real_bike_monthly_growth"]["expected_table"]
    assert [row["total_cnt"] for row in bike] == [4636, 2886, 7355, 4479]
    assert bike[1]["growth_percent"] == pytest.approx((2886 / 4636 - 1) * 100)

    sec = by_id["real_sec_apple_ytd_to_quarter"]["expected_table"]
    assert [row["quarterly_revenue_usd_millions"] for row in sec] == [124300, 95359, 94036]


def test_v3_real_cases_cover_composable_tool_families():
    cases, _, _ = load_suite(SUITE)
    real = [case for case in cases if case["id"].startswith("real_")]
    required = {tool for case in real for tool in case["evaluation"].get("required_tools", [])}
    assert {"filter", "cast", "derive", "date", "aggregate", "window",
            "broadcast", "sort", "assert"} <= required
