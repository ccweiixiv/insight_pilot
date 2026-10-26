import json

import pandas as pd
import pytest

from scripts.generate_eval_data import build, write_bundle


def test_bundle_is_reproducible_and_does_not_overwrite(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    write_bundle(first)
    write_bundle(second)
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
    with pytest.raises(FileExistsError):
        write_bundle(first)
    assert json.loads((first / "golden_cases.json").read_text())["schema_version"] == 1
    assert build(42)[0]["events.csv"] != build(43)[0]["events.csv"]


def test_rate_goldens_match_pandas_with_separate_valid_denominators():
    tables, _, cases = build()
    frame = pd.DataFrame(tables["events.csv"])
    for expected in cases[0]["expected_table"]:
        values = frame.loc[frame.group == expected["group"], expected["event"]]
        assert values.count() == expected["valid_n"]
        positive = values.sum(min_count=1)
        if expected["positive_n"] is None:
            assert pd.isna(positive)
        else:
            assert positive == expected["positive_n"]
        if expected["rate_percent"] is None:
            assert pd.isna(values.mean())
        else:
            assert values.mean() * 100 == pytest.approx(expected["rate_percent"])
    converted = frame.groupby("group").converted.mean()
    assert converted.loc["A"] == .5
    assert converted.loc["C"] == 0
    unknown = next(row for row in cases[0]["expected_table"]
                   if row["group"] == "D" and row["event"] == "converted")
    assert unknown["valid_n"] == 0 and unknown["positive_n"] is None
    assert ((frame.converted == 1) & (frame.returned == 1)).any()


def test_distribution_goldens_match_pandas():
    tables, _, cases = build()
    frame = pd.DataFrame(tables["events.csv"])
    for expected in cases[1]["expected_table"]:
        values = frame.loc[frame[expected["event"]] == expected["status"], expected["measure"]]
        actual = values.describe()
        mapping = {"n": "count", "mean": "mean", "std": "std", "min": "min",
                   "q1": "25%", "median": "50%", "q3": "75%", "max": "max"}
        for key, pandas_key in mapping.items():
            assert actual[pandas_key] == pytest.approx(expected[key])


def test_join_goldens_preserve_unknowns_and_reject_duplicate_keys():
    tables, _, cases = build()
    orders = pd.DataFrame(tables["orders.csv"])
    customers = pd.DataFrame(tables["customers.csv"]).dropna(subset=["id"])
    merged = orders.merge(customers, left_on="customer_id", right_on="id",
                          how="left", validate="many_to_one", indicator=True)
    assert len(merged) == len(orders)
    assert (merged["_merge"] == "left_only").sum() == 2
    assert merged.amount.sum() == 5500
    amounts = merged.groupby("region", dropna=False).amount.sum()
    for row in next(c for c in cases if c["id"] == "join_totals")["expected_table"]:
        actual = amounts[amounts.index.isna()].iloc[0] if row["region"] is None else amounts[row["region"]]
        assert actual == row["amount"]
    with pytest.raises(pd.errors.MergeError):
        orders.merge(pd.DataFrame(tables["customers_duplicate.csv"]),
                     left_on="customer_id", right_on="id", validate="many_to_one")


def test_growth_goldens_match_observed_periods():
    tables, _, cases = build()
    frame = pd.DataFrame(tables["monthly.csv"])
    previous = frame.groupby("group").revenue.shift()
    frame["growth"] = (frame.revenue / previous.where(previous != 0) - 1) * 100
    for expected in next(c for c in cases if c["id"] == "observed_growth")["expected_table"]:
        actual = frame.loc[(frame.group == expected["group"]) &
                           (frame.month == expected["month"]), "growth"].iloc[0]
        if expected["growth_percent"] is None:
            assert pd.isna(actual)
        else:
            assert actual == pytest.approx(expected["growth_percent"])
