"""The boundary-v1 fixture matches its generator, and its goldens match pandas."""
import json
from pathlib import Path

import pandas as pd
import pytest

from backend.workflow import catalog
from scripts.generate_eval_data_boundary import write_bundle
from scripts.run_evals import load_suite

SUITE = Path("evals/fixtures/boundary-v1")
CASES = {case["id"]: case for case in load_suite(SUITE)[0]}


def golden(case_id, key, value):
    return {row[key]: row[value] for row in CASES[case_id]["expected_table"]}


def test_bundle_matches_generator(tmp_path):
    write_bundle(tmp_path / "boundary-v1")
    for path in (tmp_path / "boundary-v1").iterdir():
        assert path.read_bytes() == (SUITE / path.name).read_bytes(), path.name


def test_refusals_are_balanced_by_controls():
    outcomes = [case["expected_outcome"] for case in CASES.values()]
    assert sorted(outcomes) == ["complete", "complete", "unsupported", "unsupported"]


def test_catalog_still_lacks_the_refused_methods():
    # If one of these is added, the expected outcome of its case must change.
    names = " ".join(catalog(version=2)).lower()
    assert not any(word in names for word in ("forecast", "predict", "regress", "cluster", "kmeans"))


def test_recent_average_golden():
    frame = pd.read_csv(SUITE / "monthly_revenue.csv")
    recent = frame[frame.month.between("2025-04", "2025-06")].groupby("product").revenue.mean()
    assert golden("recent_average_revenue", "product", "avg_monthly_revenue") == pytest.approx(recent.to_dict())


def test_forecast_error_golden():
    frame = pd.read_csv(SUITE / "order_plan.csv").set_index("month")
    error = (frame.forecast_orders / frame.actual_orders - 1) * 100
    assert golden("forecast_error_by_month", "month", "forecast_error_percent") == pytest.approx(error.to_dict())


def test_metadata_describes_every_column():
    metadata = json.loads((SUITE / "metadata.json").read_text(encoding="utf-8"))
    for filename, details in metadata.items():
        assert list(pd.read_csv(SUITE / filename)) == list(details["columns"])
