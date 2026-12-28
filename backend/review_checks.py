"""Check a plan review's worry about the data against the data itself.

The review sees column summaries only, so it used to block sound plans over states it could not
rule out: a zero denominator, a group without valid values, a missing month. It now names the
state, and code looks for it in the source tables. Nothing of the plan is computed, and the
result is not sent to the model.
"""
import itertools
import re
from datetime import timedelta

import pandas as pd

from backend.analysis import parse_dates
from backend.models import AgentReview, DataConcern, RowCondition, ToolWorkflow
from backend.workflow import _period_ordinals


def _matches(frame: pd.DataFrame, condition: RowCondition) -> pd.Series:
    column = frame[condition.column]
    if condition.op == "is_null":
        return column.isna()
    if condition.op == "not_null":
        return column.notna()
    if condition.op == "is_blank":
        blank = column.astype("string").str.strip().eq("").fillna(False)
        # "Blank" is also said of missing values, so their presence leaves the worry open.
        if not blank.any() and column.isna().any():
            raise ValueError("空白可能是指缺值")
        return blank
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


def _possible(column: pd.Series, conditions: list[RowCondition]) -> bool:
    """Whether any value could meet all conditions on one column, tried on values around the limits."""
    values = [item.value for item in conditions if item.value is not None]
    if pd.api.types.is_bool_dtype(column):
        probe = pd.Series([True, False, None], dtype="boolean")
    elif pd.api.types.is_numeric_dtype(column):
        limits = sorted(map(float, values))
        middles = [(low + high) / 2 for low, high in itertools.pairwise(limits)]
        probe = pd.Series([*limits, *middles, *(x + d for x in limits for d in (-1, 1)), 0.0, None], dtype="float64")
    elif pd.api.types.is_datetime64_any_dtype(column):
        limits = parse_dates(pd.Series(values, dtype="object"))[0]
        day = timedelta(days=1)
        probe = pd.concat([limits, limits - day, limits + day, limits.shift(len(limits))], ignore_index=True)
    else:
        probe = pd.Series([*values, "", "\0", None], dtype="string")
    frame = pd.DataFrame({conditions[0].column: probe})
    return bool(pd.concat([_matches(frame, item) for item in conditions], axis=1).all(axis=1).any())


def _all_match(frame: pd.DataFrame, conditions: list[RowCondition]) -> pd.Series:
    if not conditions:
        raise ValueError("缺少條件")
    # "Below 0" and "above 100" in one item was meant as either; no row can be both, so finding
    # none would prove nothing.
    for name in {item.column for item in conditions}:
        same = [item for item in conditions if item.column == name]
        if len(same) > 1 and not _possible(frame[name], same):
            raise ValueError("條件互相矛盾")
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


def occurs(concern: DataConcern, frames: dict[str, pd.DataFrame],
           workflow: ToolWorkflow | None = None) -> bool | None:
    """Whether the source data is in the state the review worries about; None if that cannot be told."""
    try:
        frame, concern = _resolve(concern, frames)
        if concern.kind == "rows_match":
            return bool(_all_match(frame, concern.conditions).any())
        if concern.kind == "group_without_match":
            matched = _all_match(frame, concern.conditions)
            if not concern.by:
                # "No TSMC row" is about the whole table. "No valid score" names nothing to look
                # for, so the review more likely left out the groups it meant.
                sought = any(item.op in ("eq", "gt", "ge", "lt", "le") for item in concern.conditions)
                return not matched.any() if sought else None
            return bool((~matched.groupby([frame[name] for name in concern.by], dropna=False).any()).any())
        if concern.kind == "duplicate":
            return bool(frame.duplicated(concern.by).any()) if concern.by else None
        if concern.column is None or concern.grain is None:
            return None
        # Stores can each miss a month that the table as a whole has, so also look within the
        # groups the plan's own window steps use.
        by = list(dict.fromkeys(concern.by + [
            name for step in (workflow.steps if workflow else []) if step.tool == "window"
            for name in step.parameters.get("by") or [] if name in frame.columns]))
        by = [name for name in by if name != concern.column]
        ordinals = _period_ordinals(frame[concern.column], concern.grain)
        if ordinals.isna().any():
            return None
        periods = frame[by].assign(__period=ordinals).drop_duplicates().sort_values("__period")
        steps = (periods.groupby(by, dropna=False)["__period"].diff() if by
                 else periods["__period"].diff())
        steps = steps.dropna()
        # Groups of a single period each have nothing to compare, which is not the same as no gap.
        return bool(steps.ne(1).any()) if len(steps) else None
    except (KeyError, ValueError, TypeError):
        return None


def settle_review(review: AgentReview, frames: dict[str, pd.DataFrame],
                  workflow: ToolWorkflow | None = None) -> AgentReview:
    """Let a plan through when every reason to block it is a data state that does not occur."""
    if review.approved or not review.data_concerns or (review.other_problem or "").strip():
        return review
    if any(occurs(concern, frames, workflow) is not False for concern in review.data_concerns):
        return review
    return AgentReview(approved=True, requirement_id=review.requirement_id, data_concerns=review.data_concerns,
                       reason=f"計畫可行。審核曾提出一項疑慮，程式查核來源資料後確認沒有這種情況：{review.reason}")
