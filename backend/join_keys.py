"""Ask before joining on a key the user never settled.

The planner picks one column to match the other table's key. When a second column in
the same table matches just as well, that choice changes every number downstream, and a
model will usually make it silently. This check uses the data, not the model: if another
eligible column covers the key at least as well, and no single piece of the user's
request or the dataset descriptions names the chosen pair, the plan stops with a
clarification question listing the candidates.
"""
import re
from typing import Any

import pandas as pd

MIN_COVERAGE = 0.8  # share of one side's distinct key values found in the other column


def _values(series: pd.Series) -> set[str]:
    return set(series.dropna().astype(str))


def _coverage(values: set[str], series: pd.Series) -> float:
    return len(values & _values(series)) / len(values) if values else 0.0


def _mentioned(name: str, text: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) is not None


def _short(column: str) -> str:
    return column.split("::", 1)[-1]


def _statements(request: dict[str, Any], profiles: dict[str, Any]) -> list[str]:
    """Each piece of text that could state a relationship, kept separate on purpose."""
    texts = [request.get("original", ""), *request.get("revisions", [])]
    for profile in profiles.values():
        texts.append(profile.description)
        texts.extend(f"{_short(column.name)}：{column.description}"
                     for column in profile.columns if column.description)
    return [text for text in texts if text]


def _eligible(profile, column: str, frame: pd.DataFrame, unique: bool) -> bool:
    details = next((item for item in profile.columns if item.name == column), None)
    if details is not None and (details.role == "measure" or details.dtype == "date"):
        return False
    return frame[column].dropna().is_unique == unique


def _alternatives(own: str, other: str, frames, profiles) -> list[str]:
    """Columns in own's table that match other's values at least as well as own does."""
    source, other_source = own.split("::", 1)[0], other.split("::", 1)[0]
    frame, target = frames[source], frames[other_source][other]
    wanted = _values(target)
    chosen = _coverage(wanted, frame[own])
    unique = frame[own].dropna().is_unique
    found = []
    for column in frame.columns:
        if column == own or not _eligible(profiles[source], column, frame, unique):
            continue
        score = _coverage(wanted, frame[column])
        if score >= MIN_COVERAGE and score >= chosen:
            found.append(column)
    return found


def _source_column(name: str, table: str, steps: dict[str, Any], schemas: dict[str, Any]) -> str | None:
    """Follow a column back to the source column holding the same values, or None if it was computed.

    A key whose nulls were filled in place still counts as that source column.
    """
    while table in steps:
        step = steps[table]
        params = step.parameters if isinstance(step.parameters, dict) else step.parameters.model_dump()
        if step.tool == "project":
            renamed = {new: old for old, new in (params.get("rename") or {}).items()}
            name = renamed.get(name, name)
        elif step.tool == "cast":
            name = next((item["column"] for item in params["casts"] if item["output"] == name), name)
        elif step.tool == "union" or (step.tool == "aggregate" and name not in params["by"]):
            return None  # mixes two tables, or a total that reuses a column name
        table = next((ref for ref in step.inputs if name in schemas[ref]["fields"]), None)
    return name if table is not None else None


def ambiguous_join_keys(workflow, frames: dict[str, pd.DataFrame], profiles: dict[str, Any],
                        request: dict[str, Any], schemas: dict[str, Any]) -> list[dict[str, Any]]:
    """Return clarification questions for joins whose key choice is ambiguous and unstated.

    `schemas` is what `validate_semantics` returned for this plan.
    """
    statements = _statements(request, profiles)
    questions = []
    steps = {step.id: step for step in workflow.steps}
    for step in workflow.steps:
        if step.tool != "join":
            continue
        params = step.parameters if isinstance(step.parameters, dict) else step.parameters.model_dump()
        left_keys = params.get("on") or params.get("left_on") or []
        right_keys = params.get("on") or params.get("right_on") or []
        if len(left_keys) != 1 or len(right_keys) != 1:
            continue  # composite keys are explicit enough to leave alone
        # Plans often rename keys before joining, so judge the source columns behind them.
        left = _source_column(left_keys[0], step.inputs[0], steps, schemas)
        right = _source_column(right_keys[0], step.inputs[1], steps, schemas)
        if not left or not right or "::" not in left or "::" not in right:
            continue  # a computed key, or a single-source plan with no cross-table key to choose
        if left.split("::", 1)[0] == right.split("::", 1)[0]:
            continue  # two branches of one table joined back together
        if left.split("::", 1)[0] not in frames or right.split("::", 1)[0] not in frames:
            continue
        if any(_mentioned(_short(left), text) and _mentioned(_short(right), text) for text in statements):
            continue
        for own, other in ((right, left), (left, right)):
            candidates = _alternatives(own, other, frames, profiles)
            if not candidates:
                continue
            own_file = profiles[own.split("::", 1)[0]].name
            other_file = profiles[other.split("::", 1)[0]].name
            options = [_short(column) for column in [own, *candidates]][:4]
            questions.append({
                # Options carry the candidates; naming them here would let the saved answer
                # "state" every pair at once and pass the check whatever the planner picks.
                "question": f"{other_file} 的 {_short(other)} 應對應 {own_file} 的哪個欄位？"
                            "有多個欄位都能對上，選擇不同欄位會得到不同結果。",
                "options": options,
            })
            break
    return questions
