"""Dates written as text are converted only when they have one certain reading."""
import io

import pandas as pd
import pytest

from backend import storage
from backend.analysis import parse_dates
from backend.workflow import apply_tool


def upload(*values, column="order_date"):
    data = pd.DataFrame({column: values, "n": range(len(values))}).to_csv(index=False).encode()
    return storage.parse_upload(data, "x.csv", None)[0][column]


def days(series):
    return [None if pd.isna(value) else value.strftime("%Y-%m-%d") for value in series]


@pytest.mark.parametrize(("values", "expected"), [
    (["2025-04-03", None, "2025-04-25"], ["2025-04-03", None, "2025-04-25"]),
    (["2025/4/3", "2025/4/25"], ["2025-04-03", "2025-04-25"]),
    (["2025-04-03", "2025-04-04 08:30"], ["2025-04-03", "2025-04-04"]),
    (["2025/04", "2025/05"], ["2025-04-01", "2025-05-01"]),
    (["5-Jan-2025", "6-Feb-2025"], ["2025-01-05", "2025-02-06"]),
    (["04/04/2025", "05/05/2025"], ["2025-04-04", "2025-05-05"]),
])
def test_certain_dates_are_converted(values, expected):
    assert days(upload(*values)) == expected


@pytest.mark.parametrize("values", [["03/04/2025", "25/04/2025", "11/04/2025"],
                                    ["25/04/2025", "03/04/2025", "11/04/2025"]])
def test_one_value_can_settle_the_order_wherever_it_is(values):
    assert set(days(upload(*values))) == {"2025-04-03", "2025-04-25", "2025-04-11"}


def test_month_first_data_can_settle_the_order_too():
    assert days(upload("12/1/2010 8:26", "12/13/2010 9:00", column="InvoiceDate")) == [
        "2010-12-01", "2010-12-13"]


@pytest.mark.parametrize("values", [
    ["03/04/2025", "05/04/2025"],
    ["03/04/2025 09:30", "05/04/2025 18:10"],
    ["03.04.2025", "05.04.2025"],
    ["03/04/25", "05/04/25"],
    ["25/04/03", "25/04/05"],
    ["25/04/2025", "04/26/2025"],
    ["2025-04-03", "2025-04-04", "2025-04-05", "2025-04-06", "2025-04-07", "待確認"],
    ["09:30", "18:10"],
    ["114/04/03", "114/04/05"],
])
def test_uncertain_values_keep_their_text(values):
    assert list(upload(*values, column="start_time")) == values


def test_excel_column_mixing_dates_and_text_keeps_both_and_can_be_saved():
    buffer = io.BytesIO()
    pd.DataFrame({"ship_date": [pd.Timestamp("2025-07-01"), "待確認", pd.Timestamp("2025-07-03 08:30")]}).to_excel(
        buffer, index=False)
    frame, sheet = storage.parse_upload(buffer.getvalue(), "x.xlsx", None)
    assert list(frame.ship_date) == ["2025-07-01", "待確認", "2025-07-03 08:30:00"]
    assert storage.save_dataset(frame, "x.xlsx", sheet).columns[0].dtype == "text"


def test_changing_the_type_to_date_never_picks_an_order():
    frame = pd.DataFrame({"unclear": ["03/04/2025", "05/04/2025"], "settled": ["03/04/2025", "25/04/2025"],
                          "partly": ["2025-04-03", "待確認"]})
    profile = storage.save_dataset(frame, "x.csv", None)
    with pytest.raises(ValueError, match="歧義"):
        storage.change_type(profile.id, "unclear", "date")
    storage.change_type(profile.id, "settled", "date")
    storage.change_type(profile.id, "partly", "date")
    saved = storage.get_dataset(profile.id)[0]
    assert list(saved.unclear) == ["03/04/2025", "05/04/2025"]
    assert days(saved.settled) == ["2025-04-03", "2025-04-25"]
    assert days(saved.partly) == ["2025-04-03", None]


@pytest.mark.parametrize("value", ["03/04/2025", "03/04/2025 09:30", "03.04.2025", "25/04/03"])
def test_analysis_refuses_an_unclear_order_unless_the_format_is_stated(value):
    with pytest.raises(ValueError, match="歧義"):
        parse_dates(pd.Series([value]))
    cast = {"column": "d", "dtype": "date", "output": "day"}
    with pytest.raises(ValueError, match="歧義"):
        apply_tool("cast", [pd.DataFrame({"d": [value]})], {"casts": [cast]}, version=2)


def test_cast_with_a_stated_format_reads_the_time_too():
    out, _ = apply_tool("cast", [pd.DataFrame({"d": ["03/04/2025 09:30"]})], {"casts": [
        {"column": "d", "dtype": "date", "output": "day", "format": "%d/%m/%Y %H:%M"}]}, version=2)
    assert out.day[0] == pd.Timestamp("2025-04-03 09:30")
