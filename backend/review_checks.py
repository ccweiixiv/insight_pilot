"""Check a plan review's worry about the data against the data itself.

The review sees column summaries only, so it used to block sound plans over states it could not
rule out: a zero denominator, a group without valid values, a missing month. It now names the
state, and code looks for it in the source tables. Nothing of the plan is computed, and the
result is not sent to the model.
"""
import re

import pandas as pd

from backend.analysis import parse_dates
from backend.models import AgentReview, DataConcern, RowCondition
from backend.workflow import _period_ordinals


def _matches(frame: pd.DataFrame, condition: RowCondition) -> pd.Series:
    column = frame[condition.column]
    if condition.op == "is_null":
        return column.isna()
    if condition.op == "not_null":
        return column.notna()
    if condition.op == "is_blank":
        return column.astype("string").str.strip().eq("").fillna(False)
    if condition.value is None:
        raise ValueError("缺少比較值")
    value: object = condition.value
    if pd.api.types.is_bool_dtype(column):
        column = column.astype("string").str.lower()
        value = condition.value.lower()
    elif pd.api.types.is_numeric_dtype(column):
        value = float(condition.value)
    elif pd.api.types.is_datetime64_any_dtype(column):
        value = parse_dates(pd.Series([condition.value]))[0].iloc[0]
        if pd.isna(value):
            raise ValueError("看不懂日期")
    elif condition.op not in ("eq", "ne"):
        raise ValueError("文字欄位不能比大小")
    else:
        column = column.astype("string")
    result = getattr(column, condition.op)(value)
    return (result & column.notna()).fillna(False).astype(bool)


def _all_match(frame: pd.DataFrame, conditions: list[RowCondition]) -> pd.Series:
    if not conditions:
        raise ValueError("缺少條件")
    result = pd.Series(True, index=frame.index)
    for condition in conditions:
        result &= _matches(frame, condition)
    return result


def _resolve(concern: DataConcern, frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, DataConcern]:
    """Find the table and columns meant, whichever of their names the review used.

    A plan calls a lone source `source`, but the review also sees its dataset id; with several
    sources the columns carry a `data_<id>::` prefix that the review may leave out.
    """
    names = [name for name in frames if name == concern.source or name.removeprefix("data_") == concern.source]
    if not names and len(frames) == 1 and re.fullmatch(r"(data_)?[0-9a-f]{32}", concern.source):
        names = list(frames)
    frame = frames[names[0]] if names else frames[concern.source]

    def column(name: str) -> str:
        found = [item for item in map(str, frame.columns) if name in (item, item.split("::", 1)[-1])]
        found = found or [item for item in map(str, frame.columns) if name.split("::", 1)[-1] == item]
        if len(found) != 1:
            raise KeyError(name)
        return found[0]

    return frame, concern.model_copy(update={
        "by": [column(name) for name in concern.by],
        "column": column(concern.column) if concern.kind == "period_gap" and concern.column else None,
        "conditions": [item.model_copy(update={"column": column(item.column)}) for item in concern.conditions]})


def occurs(concern: DataConcern, frames: dict[str, pd.DataFrame]) -> bool | None:
    """Whether the source data is in the state the review worries about; None if that cannot be told."""
    try:
        frame, concern = _resolve(concern, frames)
        if concern.kind == "rows_match":
            return bool(_all_match(frame, concern.conditions).any())
        if concern.kind == "group_without_match":
            if not concern.by:
                return None
            matched = _all_match(frame, concern.conditions)
            return bool((~matched.groupby([frame[name] for name in concern.by], dropna=False).any()).any())
        if concern.kind == "duplicate":
            return bool(frame.duplicated(concern.by).any()) if concern.by else None
        if concern.column is None or concern.grain is None:
            return None
        ordinals = _period_ordinals(frame[concern.column], concern.grain)
        if ordinals.isna().any():
            return None
        periods = frame[concern.by].assign(__period=ordinals).drop_duplicates().sort_values("__period")
        steps = (periods.groupby(concern.by, dropna=False)["__period"].diff() if concern.by
                 else periods["__period"].diff())
        return bool(steps.dropna().ne(1).any())
    except (KeyError, ValueError, TypeError):
        return None


def settle_review(review: AgentReview, frames: dict[str, pd.DataFrame]) -> AgentReview:
    """Let a plan through when every reason to block it is a data state that does not occur."""
    if review.approved or not review.data_concerns:
        return review
    if any(occurs(concern, frames) is not False for concern in review.data_concerns):
        return review
    return AgentReview(approved=True, requirement_id=review.requirement_id, data_concerns=review.data_concerns,
                       reason=f"計畫可行。審核曾提出一項疑慮，程式查核來源資料後確認沒有這種情況：{review.reason}")
