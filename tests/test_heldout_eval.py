import json
import math
from pathlib import Path

import pandas as pd

from scripts.generate_eval_data_heldout import write_bundle
from scripts.run_evals import load_suite

SUITE = Path("evals/fixtures/heldout-v1")


def _expected(case_id):
    cases, _, _ = load_suite(SUITE)
    return next(case for case in cases if case["id"] == case_id)["expected_table"]


def _same(rows, frame, key):
    """Compare golden rows with a pandas result, ignoring row order; NaN equals None."""
    actual = {row[key]: row for row in frame.to_dict("records")}
    assert set(actual) == {row[key] for row in rows}
    for row in rows:
        for column, wanted in row.items():
            got = actual[row[key]][column]
            if wanted is None:
                assert got is None or (isinstance(got, float) and math.isnan(got)), (row, column)
            elif isinstance(wanted, (int, float)):
                assert math.isclose(float(got), float(wanted), rel_tol=1e-9), (row, column)
            else:
                assert got == wanted, (row, column)


def test_heldout_bundle_loads_and_matches_generator(tmp_path):
    cases, metadata, _ = load_suite(SUITE)
    assert len(cases) == 9
    assert set(metadata) == {path.name for path in SUITE.glob("*.csv")}
    generated = tmp_path / "heldout-v1"
    write_bundle(generated)
    for filename in ("metadata.json", "evaluation_specs.json", "golden_cases.json", "manifest.json"):
        assert json.loads((generated / filename).read_text()) == json.loads((SUITE / filename).read_text())
    assert (generated / "README.md").read_text() == (SUITE / "README.md").read_text()


def test_heldout_questions_do_not_name_tools():
    cases, _, _ = load_suite(SUITE)
    for case in cases:
        for word in ("union", "broadcast", "melt", "assert", "join", "window", "derive", "aggregate"):
            assert word not in case["question"].lower(), (case["id"], word)


def test_churn_rate_golden():
    frame = pd.read_csv(SUITE / "subscriptions.csv").dropna(subset=["churned"])
    result = frame.groupby("plan").agg(churned_customers=("churned", "sum"),
                                       known_customers=("churned", "size")).reset_index()
    result["churn_percent"] = result.churned_customers / result.known_customers * 100
    _same(_expected("churn_rate_by_plan"), result, "plan")


def _shipments_with_region():
    shipments = pd.read_csv(SUITE / "shipments.csv")
    stores = pd.read_csv(SUITE / "stores.csv")
    return shipments.merge(stores, on="store_id", how="inner", validate="many_to_one")


def test_region_totals_golden():
    result = _shipments_with_region().groupby("region").amount.sum().rename("total_amount").reset_index()
    _same(_expected("region_shipment_totals"), result, "region")
    shipments = pd.read_csv(SUITE / "shipments.csv")
    assert len(shipments) - len(_shipments_with_region()) == 2


def test_store_share_golden():
    merged = _shipments_with_region()
    result = merged.groupby(["store_id", "region"]).amount.sum().rename("store_amount").reset_index()
    result["region_share_percent"] = (result.store_amount
                                      / result.groupby("region").store_amount.transform("sum") * 100)
    _same(_expected("store_share_within_region"), result, "store_id")


def test_price_list_has_the_duplicate_the_case_depends_on():
    prices = pd.read_csv(SUITE / "price_list.csv")
    assert prices.product_code.duplicated().any()


def test_mom_growth_golden():
    frame = pd.read_csv(SUITE / "monthly_active.csv")
    frame["period"] = pd.PeriodIndex(frame.month, freq="M")
    frame = frame.sort_values("period").reset_index(drop=True)
    previous = frame.active_users.shift()
    consecutive = (frame.period - frame.period.shift()).map(lambda gap: getattr(gap, "n", None)) == 1
    frame["mom_growth_percent"] = ((frame.active_users / previous - 1) * 100).where(consecutive)
    _same(_expected("mom_growth_with_gap"), frame, "active_users")


def test_survey_golden_excludes_zero_code():
    frame = pd.read_csv(SUITE / "survey.csv")
    valid = frame[frame.score.notna() & (frame.score != 0)]
    result = valid.groupby("department").agg(valid_responses=("score", "size"),
                                             avg_score=("score", "mean")).reset_index()
    _same(_expected("survey_score_with_code"), result, "department")


def test_member_keys_are_genuinely_ambiguous():
    invoices = pd.read_csv(SUITE / "invoices.csv")
    members = pd.read_csv(SUITE / "members.csv")
    by_id = invoices.merge(members, left_on="buyer_code", right_on="member_id").groupby("tier").amount.sum()
    by_referral = invoices.merge(members, left_on="buyer_code", right_on="referral_code").groupby("tier").amount.sum()
    assert set(invoices.buyer_code) <= set(members.member_id)
    assert set(invoices.buyer_code) <= set(members.referral_code)
    assert not by_id.equals(by_referral)


def test_top_stores_golden():
    frame = pd.read_csv(SUITE / "shipments.csv").dropna(subset=["store_id"])
    result = frame.groupby("store_id").amount.sum().nlargest(3).rename("total_amount").reset_index()
    _same(_expected("top_stores_by_amount"), result, "store_id")
