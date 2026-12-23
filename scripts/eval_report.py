"""Reliability summary for eval runs: pass^k, intervals, failure modes and the Done Bar.

Failure modes, their severity and the case mapping live in evals/failure_modes.json;
evals/failure_modes.md explains them.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

CATALOG = json.loads(
    (Path(__file__).resolve().parent.parent / "evals" / "failure_modes.json").read_text(encoding="utf-8"))
MODES: dict[str, dict[str, str]] = CATALOG["modes"]


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a pass rate. Units must be independent, so count cases, not repeats."""
    if not total:
        return 0.0, 1.0
    rate, spread = passed / total, z * z / total
    centre = (rate + spread / 2) / (1 + spread)
    half = z * math.sqrt(rate * (1 - rate) / total + spread / (4 * total)) / (1 + spread)
    return max(0.0, centre - half), min(1.0, centre + half)


def _case_state(trials: list[dict[str, Any]], repeat: int) -> bool | None:
    """pass^k for one case: any real failure decides it; missing valid trials leave it open."""
    valid = [item for item in trials if not item.get("environment_error")]
    if any(not item["passed"] for item in valid):
        return False
    return True if len(valid) >= repeat else None


def _rate(states: list[bool | None]) -> dict[str, Any]:
    decided = [state for state in states if state is not None]
    passed = sum(decided)
    low, high = wilson(passed, len(decided))
    return {"passed": passed, "cases": len(decided), "undecided": len(states) - len(decided),
            "rate": passed / len(decided) if decided else None, "ci95": [round(low, 4), round(high, 4)]}


def _done_bar(suite: str, states: dict[str, bool | None], critical: int, repeat: int) -> dict[str, Any]:
    known = CATALOG["suites"].get(suite)
    bar = CATALOG["done_bar"]
    if not known or known["legacy"]:
        return {"verdict": "不適用", "reasons": ["這組題目不屬於現行回歸集"]}
    if critical:
        return {"verdict": "未達標", "reasons": [f"發生 {critical} 次 critical 失敗"]}
    regression = {case for case in known["cases"] if case not in known["capability"]}
    reasons = []
    if repeat < bar["repeat"]:
        reasons.append(f"每題只跑 {repeat} 輪，至少需要 {bar['repeat']} 輪")
    if missing := regression - set(states):
        reasons.append(f"有 {len(missing)} 個回歸案例沒有執行")
    if undecided := [case for case in regression & set(states) if states[case] is None]:
        reasons.append(f"有 {len(undecided)} 個回歸案例因環境錯誤而缺少有效結果")
    if reasons:
        return {"verdict": "無法判定", "reasons": reasons}
    passed = sum(bool(states[case]) for case in regression)
    met = passed / len(regression) >= bar["pass_all_rate"]
    return {"verdict": "達標" if met else "未達標",
            "reasons": [f"回歸集 {passed}/{len(regression)} 題每輪都通過，門檻 {bar['pass_all_rate']:.0%}"]}


def reliability(results: list[dict[str, Any]], suite: str, repeat: int) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_case.setdefault(item["case_id"], []).append(item)
    valid = [item for item in results if not item.get("environment_error")]
    states = {case: _case_state(trials, repeat) for case, trials in by_case.items()}
    seen = {case: [item for item in trials if not item.get("environment_error")]
            for case, trials in by_case.items()}
    occurred = Counter(mode for item in valid for mode in item["failure_modes"])
    guards = (CATALOG["suites"].get(suite) or {}).get("cases", {})
    critical = [f"{item['case_id']}-r{item['repeat']}" for item in valid
                if any(MODES[mode]["severity"] == "critical" for mode in item["failure_modes"])]
    usage = [item["usage"] for item in results if item.get("usage")]
    elapsed = [item["elapsed_ms"] for item in results if item.get("elapsed_ms") is not None]
    return {
        "repeat": repeat, "trials": len(results), "valid_trials": len(valid),
        "environment_errors": len(results) - len(valid),
        "pass_at_1": sum(item["passed"] for item in valid) / len(valid) if valid else None,
        "pass_any_k": _rate([any(item["passed"] for item in trials) if trials else None
                             for trials in seen.values()]),
        "pass_all_k": _rate(list(states.values())),
        "critical_failures": critical,
        "failures_by_mode": {mode: occurred[mode] for mode in MODES if occurred[mode]},
        "pass_all_k_by_guarded_mode": {
            mode: _rate([state for case, state in states.items() if guards.get(case) == mode])
            for mode in MODES if any(guards.get(case) == mode for case in states)},
        "unstable_cases": [case for case, trials in seen.items()
                           if len({item["passed"] for item in trials}) == 2],
        "input_tokens": sum(item["input_tokens"] for item in usage),
        "output_tokens": sum(item["output_tokens"] for item in usage),
        "median_elapsed_ms": round(statistics.median(elapsed)) if elapsed else None,
        "done_bar": _done_bar(suite, states, len(critical), repeat),
    }


def _percent(rate: dict[str, Any]) -> str:
    if rate["rate"] is None:
        return "無有效結果"
    low, high = rate["ci95"]
    open_cases = f"，另有 {rate['undecided']} 題無法判定" if rate["undecided"] else ""
    return f"{rate['passed']}/{rate['cases']}（{rate['rate']:.0%}，95% 區間 {low:.0%}–{high:.0%}）{open_cases}"


def summary_lines(data: dict[str, Any]) -> list[str]:
    k = data["repeat"]
    bar = data["done_bar"]
    lines = ["## 可靠度摘要", "", f"- **達標標準：{bar['verdict']}**（{'；'.join(bar['reasons'])}）",
             f"- **critical 失敗：{len(data['critical_failures'])} 次**"
             + (f"（{'、'.join(data['critical_failures'])}）" if data["critical_failures"] else ""),
             f"- pass^{k}（{k} 輪全部通過的案例）：{_percent(data['pass_all_k'])}",
             f"- pass@{k}（至少通過一輪的案例）：{_percent(data['pass_any_k'])}"]
    if data["pass_at_1"] is not None:
        lines.append(f"- 單輪平均通過率：{data['pass_at_1']:.0%}（{data['valid_trials']} 次有效試驗）")
    if data["environment_errors"]:
        lines.append(f"- 環境錯誤：{data['environment_errors']} 次，不計入通過率")
    if data["unstable_cases"]:
        lines.append(f"- 時過時不過的案例：{'、'.join(data['unstable_cases'])}")
    if data["input_tokens"]:
        lines.append(f"- Token：輸入 {data['input_tokens']:,}、輸出 {data['output_tokens']:,}"
                     f"，平均每次試驗 {(data['input_tokens'] + data['output_tokens']) / data['trials']:,.0f}")
    if data["median_elapsed_ms"] is not None:
        lines.append(f"- 每次試驗耗時中位數：{data['median_elapsed_ms'] / 1000:.1f} 秒")
    lines += ["", f"| 失敗模式 | 嚴重度 | 發生次數 | 防範案例 pass^{k} |", "| --- | --- | ---: | ---: |"]
    for mode, details in MODES.items():
        guarded = data["pass_all_k_by_guarded_mode"].get(mode)
        cell = f"{guarded['passed']}/{guarded['cases']}" if guarded else "—"
        lines.append(f"| {details['title']} | {details['severity']} | "
                     f"{data['failures_by_mode'].get(mode, 0)} | {cell} |")
    return lines
