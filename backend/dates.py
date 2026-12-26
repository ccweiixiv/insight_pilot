"""Decide whether dates written as text have one certain reading."""
import pandas as pd
from pandas.tseries.api import guess_datetime_format


def as_text(series: pd.Series) -> pd.Series:
    """Write every value as text. Excel columns can mix real dates with text."""
    return series.map(
        lambda value: value if isinstance(value, str) else str(value).removesuffix(" 00:00:00"),
        na_action="ignore")


def read_dates(series: pd.Series) -> pd.Series | None:
    """Convert a text column only if one reading fits every value, otherwise return None."""
    text = series.dropna().str.strip()
    if text.empty:
        return None
    month_first = guess_datetime_format(text.iloc[0])
    if month_first is None:
        formats = ["%Y/%m"]
    elif month_first.startswith("%Y-%m-%d"):
        formats = ["ISO8601"]
    elif month_first.startswith("%Y"):
        formats = [month_first]
    else:
        formats = [month_first, guess_datetime_format(text.iloc[0], dayfirst=True)]
    readings = [pd.to_datetime(text, format=item, errors="coerce") for item in formats]
    readings = [item for item in readings
                if pd.api.types.is_datetime64_any_dtype(item) and item.notna().all()]
    if not readings or not all(item.equals(readings[0]) for item in readings):
        return None
    return readings[0].reindex(series.index)


def ambiguous_example(series: pd.Series) -> str | None:
    """Return a value whose day, month or year position cannot be told from the value itself."""
    text = series.dropna().astype(str).str.strip()
    parts = text.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})(?:[T\s].*)?$")
    first, second = (pd.to_numeric(parts[column], errors="coerce") for column in (0, 1))
    either_order = (first <= 12) & (second <= 12) & (first != second)
    unclear = text[either_order | parts[2].str.len().eq(2)]
    return None if unclear.empty else unclear.iloc[0]


def misordered_text(series: pd.Series) -> str | None:
    """Return a value from text whose alphabetical order would differ from its real order.

    "9" sorts after "10" and "2025/4/3" after "2025/12/1", so the smallest or largest text
    would be wrong. ISO dates such as 2025-04-03 sort correctly and are not reported.
    """
    text = series.dropna().astype(str).str.strip()
    if text.empty:
        return None
    if pd.to_numeric(text, errors="coerce").notna().all():
        return text.iloc[0]
    looks_like_date = text.str.match(r"\d{1,4}[/.-]\d{1,2}(?:[/.-]\d{1,4})?(?!\d)")
    iso = text.str.match(r"\d{4}-\d{2}(?:-\d{2})?(?:[ T]\d{2}:\d{2}.*)?$")
    unsafe = text[looks_like_date & ~iso]
    return None if unsafe.empty else unsafe.iloc[0]
