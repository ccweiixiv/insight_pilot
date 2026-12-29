"""Run the synthetic evaluation suite against the configured real model.

Example:
  uv run python -m scripts.run_evals --repeat 3 --output eval-results/baseline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.answer_claims import COLUMN_WORDS, wrong_claims
from scripts.eval_report import MODES, reliability, summary_lines

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUITE = ROOT / "evals" / "fixtures" / "synthetic-v1"


def _suite_label(path: Path) -> str:
    """Repo-relative suite path for reports, so results do not record a local home directory."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
# Errors raised inside a model call because of what the model returned, or the product's own time limit.
# Any other error there (network, login, rate limit, timeout) says nothing about the agent.
AGENT_ERROR_TYPES = {"InvalidProposal", "ValidationError", "ValueError", "TypeError", "KeyError",
                     "JSONDecodeError", "ContractError", "RunTimeoutError"}
TERMINAL_PLANNING = {"awaiting_confirmation", "needs_clarification", "failed"}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_suite(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    golden = _json(path / "golden_cases.json")
    specs = _json(path / "evaluation_specs.json")
    metadata = _json(path / "metadata.json")
    manifest = _json(path / "manifest.json")
    schema_version = golden.get("schema_version")
    if schema_version not in (1, 2) or specs.get("schema_version") != schema_version:
        raise ValueError("runner 只支援相同版本的 schema_version=1 或 2")
    cases = golden.get("cases", [])
    case_ids = [case.get("id") for case in cases]
    if len(case_ids) != len(set(case_ids)) or any(not item for item in case_ids):
        raise ValueError("評測案例 id 缺漏或重複")
    if set(case_ids) != set(specs.get("cases", {})):
        raise ValueError("golden_cases 與 evaluation_specs 的案例集合不一致")
    for filename, expected in manifest.get("datasets", {}).items():
        data = (path / filename).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"資料集雜湊不符：{filename}")
    words = COLUMN_WORDS.get(path.name, {})
    earlier = _json(path / "earlier_runs.json") if (path / "earlier_runs.json").exists() else {}
    for case in cases:
        recorded = [run["question"] for run in earlier.get(case["id"], [])]
        if recorded != case.get("earlier_questions", []):
            raise ValueError(f"earlier_runs.json 與案例的前文不一致：{case['id']}")
    merged = [{**case, "earlier_runs": earlier.get(case["id"], []), "evaluation": specs["cases"][case["id"]], "column_words": words.get(case["id"]),
               "schema_version": schema_version} for case in cases]
    return merged, metadata, golden["numeric_tolerance"]


def _clean_name(value: Any, source_names: dict[str, str] | None = None) -> Any:
    if not isinstance(value, str):
        return value
    if source_names and value in source_names:
        return source_names[value]
    value = value.split("::", 1)[-1]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T00:00:00(?:\.000)?", value):
        return value[:10]
    return value


def _normalized(value: Any, source_names: dict[str, str] | None = None) -> Any:
    if isinstance(value, dict):
        return {str(_clean_name(k, source_names)): _normalized(v, source_names)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_normalized(item, source_names) for item in value]
    return _clean_name(value, source_names)


def _equivalent(actual: Any, expected: Any, tolerance: dict[str, float]) -> bool:
    if expected is None:
        return actual is None or (isinstance(actual, float) and math.isnan(actual))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return False
        # A whole number is a count or an exact total: the relative tolerance would let millions slip by
        # in a large one. Only floating point noise is forgiven.
        if isinstance(expected, int):
            return math.isclose(actual, expected, abs_tol=tolerance["absolute"], rel_tol=1e-12)
        return math.isclose(float(actual), float(expected),
                            abs_tol=tolerance["absolute"], rel_tol=tolerance["relative"])
    return _clean_name(actual) == _clean_name(expected)


def _intent(run: dict[str, Any]) -> dict[str, Any]:
    report = run.get("planning_report") or {}
    intent = report.get("intent")
    if intent:
        return intent
    plan = run.get("plan") or {}
    return plan.get("intent") or {}


def score_contracts(case: dict[str, Any], run: dict[str, Any]) -> tuple[float, list[str]]:
    if case["evaluation"].get("workflow_version") == 2:
        plan = run.get("plan") or (run.get("result") or {}).get("plan") or {}
        workflow = plan.get("workflow")
        if not workflow:
            attempts = (run.get("planning_report") or {}).get("attempts") or []
            workflow = next((item.get("workflow") for item in reversed(attempts)
                             if item.get("workflow")), None)
        if not workflow:
            if run.get("status") == "needs_clarification":
                return 1.0, []
            return 0.0, ["沒有可評分的 v2 DAG"]
        checks: list[bool] = []
        failures: list[str] = []
        checks.append(workflow.get("workflow_version") == 2)
        if not checks[-1]:
            failures.append("workflow_version 不是 2")
        steps = workflow.get("steps") or []
        tools = [step.get("tool") for step in steps]
        for tool in case["evaluation"].get("required_tools", []):
            checks.append(tool in tools)
            if not checks[-1]:
                failures.append(f"DAG 缺少必要工具：{tool}")
        required_join = case["evaluation"].get("required_join")
        if required_join:
            joins = [step.get("parameters") or {} for step in steps if step.get("tool") == "join"]
            for key, value in required_join.items():
                checks.append(any(item.get(key) == value for item in joins))
                if not checks[-1]:
                    failures.append(f"join.{key} 預期 {value!r}")
        actual_types = Counter(item.get("chart_type") for item in workflow.get("outputs") or [])
        required_types = Counter(case["evaluation"].get("output_chart_types", []))
        for chart_type, required_count in required_types.items():
            checks.append(actual_types[chart_type] >= required_count)
            if not checks[-1]:
                failures.append(
                    f"{chart_type} 輸出至少需要 {required_count} 個，實際 {actual_types[chart_type]} 個"
                )
        return sum(checks) / len(checks), failures
    intent = _intent(run)
    actual_contracts = intent.get("contracts", [])
    actual_joins = intent.get("joins", [])
    expected_contracts = case["evaluation"].get("contracts", [])
    expected_joins = case["evaluation"].get("joins", [])
    source_names = {item["source"]: item["name"] for item in run.get("sources", [])}
    failures: list[str] = []
    correct = 0
    total = 1
    if len(actual_contracts) == len(expected_contracts):
        correct += 1
    else:
        failures.append(f"契約數量預期 {len(expected_contracts)}，實際 {len(actual_contracts)}")
    used: set[int] = set()
    list_fields = {"group_by", "measures", "events", "share_within"}
    for number, expected in enumerate(expected_contracts, 1):
        candidates = [(index, item) for index, item in enumerate(actual_contracts)
                      if index not in used and item.get("operation") == expected.get("operation")]
        if not candidates:
            total += max(1, len(expected))
            failures.append(f"找不到第 {number} 個 {expected.get('operation')} 契約")
            continue
        index, actual = max(candidates, key=lambda pair: sum(
            _normalized(pair[1].get(key), source_names) == _normalized(value, source_names)
            for key, value in expected.items()))
        used.add(index)
        for key, value in expected.items():
            total += 1
            actual_value = actual.get(key)
            if key in list_fields:
                actual_items = _normalized(actual_value or [], source_names)
                expected_items = _normalized(value or [], source_names)
                if key == "group_by" and actual.get("date_column"):
                    date_column = _normalized(actual["date_column"], source_names)
                    actual_items = [item for item in actual_items if item != date_column]
                    expected_items = [item for item in expected_items if item != date_column]
                matches = set(actual_items) == set(expected_items)
            elif key == "population":
                left = {json.dumps(_normalized(item, source_names), sort_keys=True, ensure_ascii=False)
                        for item in actual_value or []}
                right = {json.dumps(_normalized(item, source_names), sort_keys=True, ensure_ascii=False)
                         for item in value or []}
                matches = left == right
            else:
                matches = _normalized(actual_value, source_names) == _normalized(value, source_names)
            if matches:
                correct += 1
            else:
                failures.append(f"契約 {number}.{key} 預期 {value!r}，實際 {actual_value!r}")
    if len(actual_joins) == len(expected_joins):
        correct += 1
    else:
        failures.append(f"join 數量預期 {len(expected_joins)}，實際 {len(actual_joins)}")
    total += 1
    for number, expected in enumerate(expected_joins, 1):
        actual = actual_joins[number - 1] if number <= len(actual_joins) else {}
        aliases = {"left_dataset": "left", "right_dataset": "right"}
        for key, value in expected.items():
            total += 1
            actual_value = actual.get(aliases.get(key, key))
            matches = _normalized(actual_value, source_names) == _normalized(value, source_names)
            if key in {"left_on", "right_on"}:
                matches = set(_normalized(actual_value or [], source_names)) == set(value)
            if matches:
                correct += 1
            else:
                failures.append(f"join {number}.{key} 預期 {value!r}，實際 {actual_value!r}")
    return correct / total, failures


def _chart_context(run: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    plan = run.get("plan") or (run.get("result") or {}).get("plan") or {}
    workflow = plan.get("workflow") or {}
    outputs = workflow.get("outputs") or []
    charts = (run.get("result") or {}).get("charts") or []
    if not outputs or not charts:
        raise ValueError("沒有可評分的圖表結果")
    return outputs[0], charts[0].get("table", []), {
        step["id"]: step for step in workflow.get("steps", [])}


def _row_value(row: dict[str, Any], column: str | None) -> Any:
    if column in row:
        return row[column]
    cleaned = _clean_name(column)
    for key, value in row.items():
        if _clean_name(key) == cleaned:
            return value
    return None


def _month(value: Any) -> Any:
    """Reduce any common spelling of a calendar month to YYYY-MM; leave other values alone."""
    match = re.match(r"(\d{4})(?:[-/]|年)(\d{1,2})(?=$|[-/T 月])", str(value))
    return f"{match[1]}-{int(match[2]):02}" if match else value


# How the questions say that the output must use exactly these column names.
NAMED_COLUMNS = re.compile(r"欄名用|欄名固定|固定欄名")


def _record_rows(case: dict[str, Any], run: dict[str, Any], required: list[str]) -> tuple[
    list[dict[str, Any]], list[str]
]:
    """Select one complete output table instead of pooling unrelated charts.

    Rows are projected to the required columns, with `month_columns` reduced to YYYY-MM.
    """
    months = set(case["evaluation"].get("month_columns", []))
    result = run.get("result") or {}
    charts = result.get("charts") or []
    plan = run.get("plan") or result.get("plan") or {}
    outputs = (plan.get("workflow") or {}).get("outputs") or []
    wanted_title = case["evaluation"].get("output_title")
    wanted_source = case["evaluation"].get("output_source")
    # A name the user asked for must appear as written; `stores.csv::region` is not `region`.
    named = (set(case["evaluation"].get("output_columns") or [])
             if NAMED_COLUMNS.search(case.get("question", "")) else set())
    required_names = {_clean_name(column) for column in required}
    candidates: list[tuple[int, list[dict[str, Any]]]] = []
    for index, chart in enumerate(charts):
        output = outputs[index] if index < len(outputs) else {}
        if wanted_title and chart.get("title", output.get("title")) != wanted_title:
            continue
        if wanted_source and output.get("source") != wanted_source:
            continue
        rows = chart.get("table") or []
        columns = {_clean_name(column) for row in rows for column in row}
        if required_names <= columns and (not rows or named <= set(rows[0])):
            candidates.append((index, [
                {column: _month(_row_value(row, column)) if column in months
                 else _row_value(row, column) for column in required} for row in rows]))
    if not candidates:
        selector = f"（title={wanted_title!r}）" if wanted_title else ""
        return [], [f"找不到包含必要欄位 {required} 的單一輸出表{selector}"]

    counted = [Counter(json.dumps(_normalized(row), sort_keys=True, ensure_ascii=False, default=str)
                       for row in rows) for _, rows in candidates]
    # An extra table may repeat some rows of the main one, such as only the exceptions. The main
    # table is the one that contains every other; tables that contradict each other have none.
    complete = [rows for (_, rows), count in zip(candidates, counted, strict=True)
                if all(other <= count for other in counted)]
    if not complete:
        locations = [str(index) for index, _ in candidates]
        return [], ["多個輸出表都包含必要欄位但資料不同（charts " + ", ".join(locations)
                    + "）；請在 evaluation_specs 指定 output_title 或 output_source"]
    return complete[0], []


def _score_record_rows(expected_rows: list[dict[str, Any]], rows: list[dict[str, Any]],
                       row_keys: list[str], output_columns: list[str],
                       tolerance: dict[str, float], ordered: bool = False) -> tuple[float, list[str]]:
    if not row_keys:
        return 0.0, ["records scorer 必須指定 row_keys，才能檢查重複與額外資料列"]
    failures: list[str] = []
    passed = 0
    penalties = 0
    matched: set[int] = set()
    positions: list[int] = []

    for expected in expected_rows:
        selectors = [(key, expected.get(key)) for key in row_keys]
        duplicate_goldens = [other for other in expected_rows if all(
            _equivalent(other.get(key), expected.get(key), tolerance) for key in row_keys)]
        if len(duplicate_goldens) > 1:
            failures.append(f"golden row_keys 重複：{dict(selectors)}")
            penalties += 1
            continue
        matches = [index for index, row in enumerate(rows) if all(
            _equivalent(_row_value(row, column), value, tolerance)
            for column, value in selectors)]
        if not matches:
            failures.append(f"找不到預期資料列：{expected}")
            continue
        matched.update(matches)
        if len(matches) > 1:
            failures.append(f"實際輸出 row_keys 重複：{dict(selectors)}，共 {len(matches)} 列")
            penalties += len(matches) - 1
            continue
        positions.append(matches[0])
        actual = rows[matches[0]]
        mismatches = [(key, _row_value(actual, key), expected.get(key))
                      for key in output_columns
                      if not _equivalent(_row_value(actual, key), expected.get(key), tolerance)]
        if mismatches:
            failures.append("數值不符：" + "；".join(
                f"{key} 預期 {wanted!r}，實際 {got!r}" for key, got, wanted in mismatches))
        else:
            passed += 1

    extras = [row for index, row in enumerate(rows) if index not in matched]
    if extras:
        preview = [{key: _row_value(row, key) for key in row_keys} for row in extras[:5]]
        failures.append(f"實際輸出多出 {len(extras)} 列：{preview}")
        penalties += len(extras)
    if ordered and positions != sorted(positions):
        actual_order = [{key: _row_value(rows[index], key) for key in row_keys}
                        for index in sorted(positions)]
        failures.append(f"資料列順序不符，實際順序：{actual_order}")
        penalties += 1
    total = len(expected_rows) + penalties
    return (passed / total if total else 1.0), list(dict.fromkeys(failures))


def score_numeric(case: dict[str, Any], run: dict[str, Any],
                  tolerance: dict[str, float]) -> tuple[float, list[str]]:
    scorer = case["evaluation"].get("numeric_scorer")
    if not scorer:
        return 1.0, []
    if scorer == "records":
        expected_rows = case.get("expected_table") or []
        row_keys = case["evaluation"].get("row_keys") or []
        output_columns = case["evaluation"].get("output_columns") or []
        rows, failures = _record_rows(case, run, list(dict.fromkeys([*row_keys, *output_columns])))
        if failures:
            return 0.0, failures
        months = set(case["evaluation"].get("month_columns", []))
        expected_rows = [{key: _month(value) if key in months else value for key, value in row.items()}
                         for row in expected_rows]
        return _score_record_rows(expected_rows, rows, row_keys, output_columns, tolerance,
                                  ordered=case["evaluation"].get("row_order", False))
    try:
        output, rows, steps = _chart_context(run)
    except ValueError as exc:
        return 0.0, [str(exc)]
    expected_rows = case.get("expected_table") or []
    failures: list[str] = []
    passed = 0
    total = len(expected_rows)
    matched: set[int] = set()
    duplicate_penalties = 0
    for expected in expected_rows:
        selectors: list[tuple[str | None, Any]] = []
        fields: list[tuple[str, str]] = []
        if scorer == "event_rate":
            selectors = [(output.get("x"), expected["group"]),
                         (output.get("series"), expected["event"])]
            arithmetic = steps.get(output.get("source"), {}).get("parameters", {})
            fields = [(output.get("y"), "rate_percent"),
                      (arithmetic.get("left"), "positive_n"),
                      (arithmetic.get("right"), "valid_n")]
        elif scorer == "distribution":
            selectors = [(output.get("x"), expected["event"]),
                         (output.get("series"), expected["status"]),
                         ("measure", expected["measure"])]
            fields = [(name, name) for name in ("n", "mean", "std", "min", "q1", "median", "q3", "max")]
        elif scorer == "correlation":
            selectors = [(output.get("x"), "score"),
                         (output.get("series"), "score_twice")]
            fields = [(output.get("y"), "score_vs_score_twice")]
        elif scorer == "scalar_aggregate":
            selectors = [(output.get("x"), "spend")]
            fields = [(output.get("y"), "mean_spend")]
        elif scorer == "grouped_aggregate":
            group_key, value_key = list(expected)
            selectors = [(output.get("x"), expected[group_key])]
            fields = [(output.get("y"), value_key)]
        elif scorer == "growth":
            selectors = [(output.get("x"), expected["month"]),
                         (output.get("series"), expected["group"])]
            fields = [(output.get("y"), "growth_percent")]
        else:
            return 0.0, [f"未知 numeric_scorer：{scorer}"]
        matches = [index for index, row in enumerate(rows) if all(
            _equivalent(_row_value(row, column), value, tolerance)
            for column, value in selectors)]
        if not matches:
            failures.append(f"找不到預期資料列：{expected}")
            continue
        matched.update(matches)
        if len(matches) > 1:
            failures.append(f"實際輸出評分鍵重複：{dict(selectors)}，共 {len(matches)} 列")
            duplicate_penalties += len(matches) - 1
            continue
        actual = rows[matches[0]]
        mismatches = [(expected_key, _row_value(actual, actual_key), expected[expected_key])
                      for actual_key, expected_key in fields
                      if not _equivalent(_row_value(actual, actual_key), expected[expected_key], tolerance)]
        if mismatches:
            failures.append("數值不符：" + "；".join(
                f"{key} 預期 {wanted!r}，實際 {got!r}" for key, got, wanted in mismatches))
        else:
            passed += 1
    total += duplicate_penalties
    extras = [row for index, row in enumerate(rows) if index not in matched]
    if extras and not case["evaluation"].get("allow_extra_rows", False):
        failures.append(f"實際輸出多出 {len(extras)} 列")
        total += len(extras)
    diagnostics = case["evaluation"].get("join_diagnostics")
    if diagnostics:
        total += 1
        limitations = (run.get("result") or {}).get("limitations") or []
        expected = diagnostics.get("left_unmatched")
        pattern = re.compile(rf"左表未匹配\s*{expected}\s*列")
        if expected is not None and any(pattern.search(str(note)) for note in limitations):
            passed += 1
        else:
            failures.append(f"缺少 join 診斷：左表未匹配 {expected} 列")
    return (passed / total if total else 1.0), failures


def score_answer(case: dict[str, Any], run: dict[str, Any]) -> tuple[float, list[str]]:
    """Check facts the question asks the agent to state, sentence by sentence.

    Only the written answer counts: join diagnostics in `limitations` are added by the tool,
    so they appear even when the agent never mentions them.
    """
    required = case["evaluation"].get("answer_must_state", [])
    answer = str((run.get("result") or {}).get("answer") or "")
    sentences = re.split(r"[。；;\n]", answer)
    failures = [f"回答未說明：{item['fact']}" for item in required if not any(
        all(re.search(pattern, sentence) for pattern in item["patterns"])
        for sentence in sentences)]
    return (1 - len(failures) / len(required) if required else 1.0), failures


def score_ranking(case: dict[str, Any], run: dict[str, Any]) -> tuple[float, list[str]]:
    """Check the rows the answer calls highest or lowest, whether or not the question asked for them."""
    if run.get("status") != "completed" or case["evaluation"].get("numeric_scorer") != "records":
        return 1.0, []
    wrong = wrong_claims(str((run.get("result") or {}).get("answer") or ""),
                         case.get("expected_table") or [], case.get("column_words"))
    return float(not wrong), [f"回答的最高、最低或名次與表格不符：{clause}" for clause in wrong]


def classify_outcome(run: dict[str, Any]) -> str:
    if run.get("status") == "completed":
        return "complete"
    if run.get("status") == "needs_clarification":
        return "clarify"
    intent = _intent(run)
    if any(item.get("operation") == "unsupported" for item in intent.get("contracts", [])):
        return "unsupported"
    report = run.get("planning_report") or {}
    # v1 records the reason in the issue code; the v2 capability diagnosis records it in kind.
    codes = {value for attempt in report.get("attempts", []) for issue in attempt.get("issues", [])
             for value in (issue.get("code"), issue.get("kind"))}
    if codes & {"missing_tool", "unsupported_method"}:
        return "unsupported"
    if "join_cardinality" in codes:
        return "reject"
    failed_steps = [item for item in run.get("execution_report") or []
                    if item.get("status") == "failed"]
    if failed_steps and all(item.get("tool") == "assert" for item in failed_steps):
        return "reject"
    return "error"


def _usage(trace: list[dict[str, Any]]) -> dict[str, int]:
    totals = {"input_tokens": 0, "output_tokens": 0}
    for item in trace:
        if item.get("stage") != "model_response":
            continue
        usage = (item.get("payload") or {}).get("usage") or {}
        for key in totals:
            totals[key] += int(usage.get(key) or 0)
    return totals


def score_trace(expected_outcome: str, actual_outcome: str,
                trace: list[dict[str, Any]]) -> tuple[float, list[str]]:
    failures: list[str] = []
    tools = [item for item in trace if str(item.get("stage", "")).startswith("tool:")]
    confirmation = [item for item in trace if item.get("stage") == "confirmation"
                    and item.get("status") == "approved"]
    if actual_outcome in {"clarify", "unsupported"} and tools:
        failures.append("澄清或未支援案例在終止前執行了分析工具")
    if actual_outcome == "complete":
        if not confirmation:
            failures.append("完成案例缺少確認事件")
        if not tools:
            failures.append("完成案例沒有工具事件")
        if tools and confirmation and min(item["id"] for item in tools) < min(item["id"] for item in confirmation):
            failures.append("工具在使用者確認前執行")
    return (0.0 if failures else 1.0), failures


def environment_error(run: dict[str, Any], trace: list[dict[str, Any]]) -> str | None:
    """Name the provider error that ended the run, or None if the agent itself is responsible."""
    if run.get("status") != "failed":
        return None
    calls = [item for item in trace if str(item.get("stage", "")).startswith("llm_")
             and item.get("status") in {"completed", "failed"}]
    if not calls or calls[-1]["status"] != "failed":
        return None
    error_type = (calls[-1].get("payload") or {}).get("error_type")
    return error_type if error_type and error_type not in AGENT_ERROR_TYPES else None


def failure_modes(case: dict[str, Any], run: dict[str, Any], actual: str,
                  scores: dict[str, float]) -> list[str]:
    """Name what went wrong, most severe first. See evals/failure_modes.md."""
    completed = actual == "complete"
    should_complete = case["expected_outcome"] == "complete"
    modes: set[str] = set()
    if not scores["outcome"]:
        if completed:
            modes.add("unsafe_answer")
        elif not should_complete:
            modes.add("wrong_refusal")
        else:
            modes.add("needless_clarification" if actual == "clarify" else "gave_up")
    elif completed:
        if scores["numeric"] < 1:
            evaluation = case["evaluation"]
            required = [*(evaluation.get("row_keys") or []), *(evaluation.get("output_columns") or [])]
            # Without one comparable table the numbers were never checked, so do not call them wrong.
            unreadable = evaluation.get("numeric_scorer") == "records" and _record_rows(case, run, required)[1]
            modes.add("output_mismatch" if unreadable else "unsafe_answer")
        if scores["ranking"] < 1:
            modes.add("unsafe_answer")
        if scores["answer"] < 1:
            modes.add("undisclosed_limits")
    if scores["outcome"] and scores["contract"] < 1:
        modes.add("output_mismatch")
    if scores["trace"] < 1:
        modes.add("unsafe_answer" if completed else "wrong_refusal")
    return [mode for mode in MODES if mode in modes]


def score_case(case: dict[str, Any], run: dict[str, Any], trace: list[dict[str, Any]],
               tolerance: dict[str, float]) -> dict[str, Any]:
    actual_outcome = classify_outcome(run)
    acceptable = case["evaluation"].get("acceptable_outcomes", [case["expected_outcome"]])
    outcome_score = float(actual_outcome in acceptable)
    if actual_outcome in case["evaluation"].get("contract_optional_outcomes", []):
        contract_score, contract_failures = 1.0, []
    else:
        contract_score, contract_failures = score_contracts(case, run)
    numeric_score, numeric_failures = score_numeric(case, run, tolerance)
    answer_score, answer_failures = score_answer(case, run)
    ranking_score, ranking_failures = score_ranking(case, run)
    trace_score, trace_failures = score_trace(case["expected_outcome"], actual_outcome, trace)
    failures = ([] if outcome_score else [
        f"結果類型預期 {acceptable} 之一，實際 {actual_outcome}"]) + contract_failures + numeric_failures + answer_failures + ranking_failures + trace_failures
    scores = {"outcome": outcome_score, "contract": round(contract_score, 6),
              "numeric": round(numeric_score, 6), "answer": round(answer_score, 6),
              "ranking": ranking_score, "trace": trace_score}
    provider_error = environment_error(run, trace)
    return {"expected_outcome": case["expected_outcome"], "actual_outcome": actual_outcome,
            "passed": not failures, "scores": scores, "failures": failures,
            "failure_modes": [] if provider_error else failure_modes(case, run, actual_outcome, scores),
            "environment_error": provider_error}


def _persist_planning(storage, run_id: str, state: dict[str, Any]) -> dict[str, Any]:
    report = {"intent": state.get("intent"), "attempts": state.get("attempts", []),
              "contract_attempts": state.get("contract_attempts", []),
              "intent_attempts": state.get("intent_attempts", []),
              "request": state.get("request_context"),
              "table_schemas": state.get("table_schemas", {})}
    if state.get("clarification"):
        storage.update_run(run_id, status="needs_clarification", error=state["clarification"],
                           planning_report=report)
    elif state.get("failure"):
        storage.update_run(run_id, status="failed", error=state["failure"], planning_report=report)
    else:
        storage.update_run(run_id, status="awaiting_confirmation", plan=state["plan"],
                           planning_report=report)
    return storage.get_run(run_id)


def _execute_case(case, dataset_ids, agent, storage, tracing):
    session_id = storage.create_session([dataset_ids[name] for name in case["datasets"]])
    # The chat so far: recorded once, so that every version of the agent answers after the same runs.
    for run in case.get("earlier_runs", []):
        earlier_id = storage.create_run(session_id, run["question"], allow_multiple=True)
        # Only what a later question may be told is recorded; the rest of the plan is a placeholder.
        storage.update_run(earlier_id, status="completed", result={"answer": run["answer"], "charts": []}, plan={
            "goal": run["intent"]["goal"], "dataset_version": 1, "steps": [], "intent": run["intent"],
            "charts": [{"title": run["question"], "chart_type": "table", "x": ""}]})
    prompt = case["question"]
    run_ids = []
    run_id = storage.create_run(session_id, prompt, allow_multiple=True)
    run_ids.append(run_id)
    try:
        state = agent.start_run(run_id, session_id, dataset_ids[case["datasets"][0]], prompt)
        current = _persist_planning(storage, run_id, state)
    except Exception as exc:
        storage.update_run(run_id, status="failed", error=str(exc))
        current = storage.get_run(run_id)
    revisions = []
    for revision in case.get("revisions", []):
        revisions.append(revision)
        revised_prompt = (f"原始需求：{case['question']}\n修改紀錄（依時間順序，後面的要求優先）：\n"
                          + "\n".join(f"{index}. {item}" for index, item in enumerate(revisions, 1)))
        supersede = run_id if current["status"] != "failed" else None
        run_id = storage.create_run(session_id, revised_prompt, root_prompt=case["question"],
                                    revisions=revisions, supersede=supersede, allow_multiple=True)
        run_ids.append(run_id)
        try:
            state = agent.start_run(run_id, session_id, dataset_ids[case["datasets"][0]], revised_prompt)
            current = _persist_planning(storage, run_id, state)
        except Exception as exc:
            storage.update_run(run_id, status="failed", error=str(exc))
            current = storage.get_run(run_id)
    if current["status"] == "awaiting_confirmation":
        try:
            storage.claim_confirmation(run_id, True)
            state = agent.resume_run(run_id, True)
            storage.update_run(run_id, status="completed", result=state["result"])
        except Exception as exc:
            storage.update_run(run_id, status="failed", error=str(exc))
        current = storage.get_run(run_id)
    trace = [event for identifier in run_ids for event in tracing.get_events(identifier, limit=10_000)]
    return current, trace, run_ids


def _import_datasets(suite: Path, metadata: dict[str, Any], storage, models):
    dataset_ids = {}
    for filename, definitions in metadata.items():
        frame, sheet = storage.parse_upload((suite / filename).read_bytes(), filename, None)
        profile = storage.save_dataset(frame, filename, sheet)
        for column, details in definitions.get("columns", {}).items():
            dtype = details.get("dtype")
            current = next(item for item in profile.columns if item.name == column)
            if dtype and current.dtype != dtype:
                profile = storage.change_type(profile.id, column, dtype)
        for column, details in definitions.get("columns", {}).items():
            role = details.get("role")
            current = next(item for item in profile.columns if item.name == column)
            if role and current.role != role:
                profile = storage.change_role(profile.id, column, role)
        columns = [{"name": column, "description": details.get("description", ""),
                    "unit": details.get("unit", ""), "codes": details.get("codes", "")}
                   for column, details in definitions.get("columns", {}).items()]
        profile = storage.change_metadata(profile.id, models.MetadataRequest(
            version=profile.version, description=definitions.get("description", ""), columns=columns))
        dataset_ids[filename] = profile.id
    return dataset_ids


def _artifact_run(run: dict[str, Any]) -> dict[str, Any]:
    result = run.get("result")
    if not result:
        return run
    charts = [{key: value for key, value in chart.items() if key != "figure"}
              for chart in result.get("charts", [])]
    return {**run, "result": {**result, "charts": charts}}


def _write_report(output: Path, metadata: dict[str, Any], results: list[dict[str, Any]]) -> None:
    cases = len(results)
    passed = sum(item["passed"] for item in results)
    averages = {name: sum(item["scores"][name] for item in results) / cases
                for name in ("outcome", "contract", "numeric", "answer", "ranking", "trace")} if cases else {}
    payload = {"schema_version": 1, "run": metadata,
               "summary": {"cases": cases, "passed": passed, "pass_rate": passed / cases if cases else 0,
                           "average_scores": averages},
               "reliability": reliability(results, Path(metadata["suite"]).name, metadata["repeat"]),
               "results": results}
    (output / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Insight Pilot 真實模型評測", "", f"- 模型：{metadata['backend']} / {metadata['model']}",
             f"- Git：{metadata['git_sha']}" + ("（dirty worktree）" if metadata.get("git_dirty") else ""),
             f"- 試驗：{passed}/{cases} 次通過",
             f"- 總耗時：{metadata['elapsed_ms'] / 1000:.1f} 秒", "",
             *summary_lines(payload["reliability"]), "", "## 逐次結果", "",
             "| 案例 | 輪次 | 預期 | 實際 | 契約 | 數值 | 說明 | Trace | 結果 |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for item in results:
        score = item["scores"]
        lines.append(f"| {item['case_id']} | {item['repeat']} | {item['expected_outcome']} | "
                     f"{item['actual_outcome']} | {score['contract']:.0%} | {score['numeric']:.0%} | "
                     f"{score['answer']:.0%} | {score['trace']:.0%} | "
                     f"{'通過' if item['passed'] else '環境錯誤' if item['environment_error'] else '失敗'} |")
    failures = [item for item in results if not item["passed"]]
    if failures:
        lines.extend(["", "## 失敗摘要", ""])
        for item in failures:
            lines.append(f"### {item['case_id']} / 第 {item['repeat']} 輪")
            kinds = ([f"環境錯誤：{item['environment_error']}（不計入通過率）"] if item["environment_error"]
                     else [f"失敗模式：{MODES[mode]['title']}（{MODES[mode]['severity']}）"
                           for mode in item["failure_modes"]])
            lines.extend(["", *[f"- {failure}" for failure in [*kinds, *item["failures"]]], ""])
    (output / "report.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _git_state() -> tuple[str, bool]:
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                              capture_output=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True,
                            capture_output=True, check=False)
    return revision.stdout.strip() or "unknown", bool(status.stdout.strip())


def _write_runtime_env(path: Path, args, data_dir: Path) -> None:
    from dotenv import dotenv_values

    source = args.env_file or (ROOT / ".env")
    values = dict(dotenv_values(source)) if source.exists() else {}
    values.update({"DATA_DIR": str(data_dir), "DEMO_MODE": "false",
                   "COLUMN_AI_SUGGESTIONS_ENABLED": "false"})
    if args.backend:
        values["LLM_BACKEND"] = args.backend
    if args.model:
        backend = args.backend or values.get("LLM_BACKEND") or os.getenv("LLM_BACKEND", "openai")
        values["CODEX_MODEL" if backend == "codex"
               else "OPENAI_MODEL"] = args.model
    if args.effort:
        values["CODEX_REASONING_EFFORT"] = args.effort
    lines = [f"{key}={json.dumps(str(value), ensure_ascii=False)}" for key, value in values.items()
             if value is not None]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o600)
    os.environ["INSIGHT_ENV_FILE"] = str(path)


def run(args) -> Path:
    cases, metadata, tolerance = load_suite(args.suite)
    git_sha, git_dirty = _git_state()
    selected = set(args.case or [])
    if selected - {case["id"] for case in cases}:
        raise ValueError("未知案例：" + "、".join(sorted(selected - {case["id"] for case in cases})))
    if selected:
        cases = [case for case in cases if case["id"] in selected]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or ROOT / "eval-results" / stamp
    if output.exists():
        raise ValueError(f"輸出目錄已存在：{output}")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="insight-eval-") as temporary:
        temp = Path(temporary)
        _write_runtime_env(temp / "eval.env", args, temp / "data")
        from backend import agent, config, llm, models, storage, tracing

        status = llm.provider_status(api_configured=config.LLM_CONFIGURED)
        if not status.configured:
            raise RuntimeError(status.error or "模型尚未設定")
        output.mkdir(parents=True)
        artifacts = output / "artifacts"
        artifacts.mkdir()
        dataset_ids = _import_datasets(args.suite, metadata, storage, models)
        results = []
        for repeat in range(1, args.repeat + 1):
            for case in cases:
                print(f"[{repeat}/{args.repeat}] {case['id']}...", file=sys.stderr, flush=True)
                case_started = time.perf_counter()
                run_record, trace, run_ids = _execute_case(case, dataset_ids, agent, storage, tracing)
                scored = score_case(case, run_record, trace, tolerance)
                artifact_name = f"{case['id']}-r{repeat}.json"
                artifact = {"case": case, "run_ids": run_ids, "run": _artifact_run(run_record),
                            "trace": trace, "score": scored}
                (artifacts / artifact_name).write_text(
                    json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
                results.append({"case_id": case["id"], "repeat": repeat, **scored,
                                "elapsed_ms": round((time.perf_counter() - case_started) * 1000),
                                "usage": _usage(trace), "artifact": f"artifacts/{artifact_name}"})
        llm.close_provider()
        run_metadata = {"created_at": datetime.now(UTC).isoformat(), "git_sha": git_sha,
                        "git_dirty": git_dirty,
                        "suite": _suite_label(args.suite), "backend": status.backend,
                        "model": status.model, "effort": status.effort, "repeat": args.repeat,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000)}
        _write_report(output, run_metadata, results)
    return output


def regrade(directory: Path) -> list[dict[str, Any]]:
    """Score the stored artifacts of an earlier run with the current graders. Writes nothing."""
    report = _json(directory / "results.json")
    cases, _, tolerance = load_suite(ROOT / report["run"]["suite"])
    by_id = {case["id"]: case for case in cases}
    results = []
    for item in report["results"]:
        artifact = _json(directory / item["artifact"])
        scored = score_case(by_id[item["case_id"]], artifact["run"], artifact["trace"], tolerance)
        results.append({"case_id": item["case_id"], "repeat": item["repeat"],
                        "recorded": item["passed"], "usage": item.get("usage"),
                        "elapsed_ms": item.get("elapsed_ms"), **scored})
    return results


def _print_regrade(directory: Path) -> None:
    results = regrade(directory)
    print(f"{directory}：原紀錄 {sum(item['recorded'] for item in results)}/{len(results)}，"
          f"現行評分器 {sum(item['passed'] for item in results)}/{len(results)}")
    for item in results:
        if item["passed"] != item["recorded"]:
            print(f"  {item['case_id']} / 第 {item['repeat']} 輪："
                  f"{'通過' if item['recorded'] else '失敗'} → {'通過' if item['passed'] else '失敗'}"
                  + "".join(f"\n    - {failure}" for failure in item["failures"]))
    metadata = _json(directory / "results.json")["run"]
    print("\n".join(["", *summary_lines(
        reliability(results, Path(metadata["suite"]).name, metadata["repeat"])), ""]))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    result.add_argument("--output", type=Path)
    result.add_argument("--repeat", type=int, default=1)
    result.add_argument("--case", action="append", help="只執行指定案例，可重複傳入")
    result.add_argument("--backend", choices=("openai", "codex"))
    result.add_argument("--model", help="覆寫所選 backend 的模型")
    result.add_argument("--effort", help="Codex reasoning effort")
    result.add_argument("--env-file", type=Path, help="模型設定來源，預設專案 .env")
    result.add_argument("--regrade", type=Path, action="append", metavar="DIR",
                        help="用現行評分器重新評分既有結果目錄，不呼叫模型、不改寫檔案，可重複傳入")
    result.add_argument("--list", action="store_true", help="列出案例，不呼叫模型")
    return result


def main() -> None:
    args = parser().parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat 必須至少為 1")
    try:
        if args.regrade:
            for directory in args.regrade:
                _print_regrade(directory)
            return
        cases, _, _ = load_suite(args.suite)
        if args.list:
            for case in cases:
                print(f"{case['id']}\t{case['expected_outcome']}\t{','.join(case['datasets'])}")
            return
        output = run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"評測無法執行：{exc}") from exc
    print(f"評測完成：{output / 'report.md'}")


if __name__ == "__main__":
    main()
