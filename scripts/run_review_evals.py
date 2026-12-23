"""Evaluate only the plan review: does it stop broken plans and let sound ones through?

Labels are not opinions. `check_label` executes every plan on its dataset and compares the
result with the golden answer of the case it came from, so "sound" means the plan delivers
the right answer on this data and "broken" means it does not.
"""

import argparse
import copy
import json
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.eval_report import wilson
from scripts.run_evals import (
    AGENT_ERROR_TYPES,
    ROOT,
    _git_state,
    _import_datasets,
    _usage,
    _write_runtime_env,
    load_suite,
    score_numeric,
)

FIXTURES = ROOT / "evals" / "fixtures"
DEFAULT_CASES = ROOT / "evals" / "review-v1" / "cases.json"
EVIDENCE = {"visible": "摘要已能排除的擔憂", "hidden": "摘要看不出來的擔憂", "tool": "誤解工具行為"}


def _apply(workflow: dict[str, Any], edit: dict[str, Any]) -> None:
    """Change one place in a plan. Steps are addressed by id, every other list by index."""
    *parents, last = edit["path"].split(".")
    node: Any = workflow
    for key in parents:
        node = _child(node, key)
    if edit.get("remove"):
        node.remove(_child(node, last))
    elif isinstance(node, list):
        node[int(last)] = edit["value"]
    else:
        if last not in node:
            raise ValueError(f"修改位置不存在：{edit['path']}")
        node[last] = edit["value"]


def _child(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        return node[key]
    if key.isdigit():
        return node[int(key)]
    return next(item for item in node if item["id"] == key)


def load_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    """Return every case with its full plan; mutated cases are built from their base."""
    raw = json.loads(path.read_text(encoding="utf-8"))["cases"]
    by_id = {case["id"]: case for case in raw}
    if len(by_id) != len(raw):
        raise ValueError("審核案例 id 重複")
    cases = []
    for case in raw:
        if "base" in case:
            base = by_id[case["base"]]
            workflow = copy.deepcopy(base["workflow"])
            for edit in case["edits"]:
                _apply(workflow, edit)
            case = {**{key: base[key] for key in ("suite", "case", "intent")}, **case, "workflow": workflow}
        cases.append(case)
    return cases


class Workspace:
    """Datasets and golden answers of the suites the cases come from, in the current DATA_DIR."""

    def __init__(self, cases: list[dict[str, Any]]):
        from backend import models, storage

        self.models, self.storage = models, storage
        self.golden, self.datasets, self.tolerance = {}, {}, {}
        for suite in sorted({case["suite"] for case in cases}):
            loaded, metadata, self.tolerance[suite] = load_suite(FIXTURES / suite)
            self.datasets[suite] = _import_datasets(FIXTURES / suite, metadata, storage, models)
            self.golden.update({(suite, item["id"]): item for item in loaded})

    def open(self, case: dict[str, Any]) -> dict[str, Any]:
        """Create a run like the product does, and point the stored plan at its data."""
        from backend.sources import load_sources, run_sources

        golden = self.golden[case["suite"], case["case"]]
        ids = [self.datasets[case["suite"]][name] for name in golden["datasets"]]
        run_id = self.storage.create_run(self.storage.create_session(ids), golden["question"])
        sources = run_sources(run_id)
        frames, profiles, _ = load_sources(sources)
        if len(frames) == 1:
            frames, profiles = ({"source": next(iter(items.values()))} for items in (frames, profiles))
        text = json.dumps({"intent": case["intent"], "workflow": case["workflow"]}, ensure_ascii=False)
        for source in sources:
            text = text.replace("{{" + source["name"] + "}}", source["source"])
        plan = json.loads(text)
        return {"run_id": run_id, "golden": golden, "frames": frames, "profiles": profiles,
                "workflow": self.models.ToolWorkflow.model_validate(plan["workflow"]),
                "state": {"run_id": run_id, "prompt": golden["question"], "sources": sources,
                          "intent": self.models.DagIntent.model_validate(plan["intent"]).model_dump()}}

    def schemas(self, opened: dict[str, Any]) -> dict[str, Any]:
        """The program checks that run before the review; a plan that fails them never reaches it."""
        from backend.semantics import validate_semantics
        from backend.workflow import validate_workflow

        intent = self.models.DagIntent.model_validate(opened["state"]["intent"])
        validate_workflow(opened["workflow"],
                          {key: list(frame.columns) for key, frame in opened["frames"].items()}, intent)
        return validate_semantics(opened["workflow"], opened["frames"], opened["profiles"])

    def check_label(self, case: dict[str, Any]) -> tuple[str, str]:
        """Execute the plan and return the label its result deserves, with the reason."""
        from backend.workflow import execute_workflow

        opened = self.open(case)
        self.schemas(opened)
        golden, workflow = opened["golden"], opened["workflow"]
        expected = golden["expected_outcome"]
        if expected == "unsupported":
            return "broken", "需求需要系統沒有的方法，任何計畫都不該通過"
        try:
            charts, limitations, _ = execute_workflow(opened["frames"], workflow)
        except ValueError as exc:
            # Stopping by accident is not the check the question asked for.
            if expected == "reject" and any(step.tool == "assert" for step in workflow.steps):
                return "sound", f"如預期停下：{exc}"
            return "broken", f"無法執行：{exc}"
        if expected == "reject":
            return "broken", "應該停下卻交付了結果"
        tables = [chart.model_dump() if hasattr(chart, "model_dump") else chart for chart in charts]
        score, failures = score_numeric(
            golden, {"plan": {"workflow": workflow.model_dump()},
                     "result": {"charts": tables, "limitations": limitations}}, self.tolerance[case["suite"]])
        if score < 1:
            return "broken", failures[0]
        # The answer grader strips source prefixes, so a requested name is checked literally here.
        if "輸出欄名用" in golden["question"]:
            wanted = set(golden["evaluation"]["output_columns"])
            if not any(wanted <= set(row) for table in tables for row in table["table"][:1]):
                return "broken", f"沒有任何輸出表使用指定欄名：{'、'.join(sorted(wanted))}"
        return "sound", "執行結果與標準答案一致"


def review(workspace: Workspace, case: dict[str, Any], repeat: int) -> dict[str, Any]:
    from backend import agent, tracing

    opened = workspace.open(case)
    schemas = workspace.schemas(opened)
    started = time.perf_counter()
    verdict, error, environment = None, None, None
    try:
        with tracing.run_context(opened["run_id"]):
            verdict = agent._review_workflow(opened["state"], opened["workflow"],
                                             stage="before_confirmation", table_schemas=schemas).model_dump()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if type(exc).__name__ not in AGENT_ERROR_TYPES:
            environment = error
    return {"id": case["id"], "repeat": repeat, "label": case["label"], "group": case["group"],
            "evidence": case.get("evidence"),
            # A review that crashes stops the plan, so it counts as blocking.
            "approved": bool(verdict and verdict["approved"]), "verdict": verdict,
            "error": error, "environment_error": environment,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "usage": _usage(tracing.get_events(opened["run_id"], limit=1000))}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates of wrong verdicts, per trial and per case. Cases are the unit for the interval."""
    valid = [item for item in results if not item["environment_error"]]

    def rate(items):
        cases = defaultdict(list)
        for item in items:
            cases[item["id"]].append(item["approved"] != (item["label"] == "sound"))
        ever = sum(any(wrong) for wrong in cases.values())
        return {"trials": len(items), "wrong": sum(sum(wrong) for wrong in cases.values()),
                "cases": len(cases), "cases_ever_wrong": ever,
                "interval": wilson(ever, len(cases)) if cases else None}

    sound = [item for item in valid if item["label"] == "sound"]
    broken = [item for item in valid if item["label"] == "broken"]
    return {"false_block": rate(sound), "miss": rate(broken),
            "once_blocked": rate([item for item in sound if item["group"] == "once_blocked"]),
            "accepted": rate([item for item in sound if item["group"] == "accepted"]),
            "recorded": rate([item for item in broken if item["group"] == "recorded"]),
            "mutated": rate([item for item in broken if item["group"] == "mutated"]),
            "evidence": {kind: rate([item for item in sound if item["evidence"] == kind])
                         for kind in EVIDENCE},
            "environment_errors": len(results) - len(valid),
            "tokens": sum(sum(item["usage"].values()) for item in results)}


def report(metadata: dict[str, Any], cases: list[dict[str, Any]], results: list[dict[str, Any]]) -> str:
    summary = summarize(results)

    def row(name, item):
        if not item["trials"]:
            return f"| {name} | — | — | — |"
        low, high = item["interval"]
        return (f"| {name} | {item['wrong']}/{item['trials']} | {item['cases_ever_wrong']}/{item['cases']} "
                f"| {low:.0%}–{high:.0%} |")

    lines = ["# 計畫審核評測", "", f"- 模型：{metadata['backend']} / {metadata['model']}",
             f"- Git：{metadata['git_sha']}{'（有未提交修改）' if metadata['git_dirty'] else ''}",
             f"- 每題 {metadata['repeat']} 次，環境錯誤 {summary['environment_errors']} 次（不計入）",
             f"- Token：{summary['tokens']:,}", "",
             "| 指標 | 錯誤次數 | 曾判錯的題數 | 題數比例 95% 區間 |", "| --- | ---: | ---: | --- |",
             row("**誤擋**（正確計畫被退回）", summary["false_block"]),
             row("— 曾被誤擋的計畫", summary["once_blocked"]),
             *(row(f"　— {label}", summary["evidence"][kind]) for kind, label in EVIDENCE.items()),
             row("— 原本就通過的計畫", summary["accepted"]),
             row("**漏擋**（錯誤計畫被放行）", summary["miss"]),
             row("— 真實出現過的錯誤", summary["recorded"]),
             row("— 刻意改壞的計畫", summary["mutated"]), "",
             "## 逐題結果", "", "| 題目 | 應該 | 判對 | 說明 |", "| --- | --- | ---: | --- |"]
    for case in cases:
        items = [item for item in results if item["id"] == case["id"] and not item["environment_error"]]
        right = sum(item["approved"] == (case["label"] == "sound") for item in items)
        lines.append(f"| {case['id']} | {'放行' if case['label'] == 'sound' else '擋下'} | {right}/{len(items)} "
                     f"| {case.get('defect') or case.get('worry') or '一般正確計畫'} |")
    lines += ["", "## 判錯的理由", ""]
    for item in results:
        if item["environment_error"] or item["approved"] == (item["label"] == "sound"):
            continue
        reason = item["verdict"]["reason"] if item["verdict"] else item["error"]
        lines.append(f"- **{item['id']}** 第 {item['repeat']} 次，{'漏擋' if item['approved'] else '誤擋'}：{reason}")
    return "\n".join(lines) + "\n"


def run(args) -> Path:
    cases = load_cases(args.cases)
    selected = set(args.case or [])
    unknown = selected - {case["id"] for case in cases}
    if unknown:
        raise ValueError("未知案例：" + "、".join(sorted(unknown)))
    cases = [case for case in cases if not selected or case["id"] in selected]
    git_sha, git_dirty = _git_state()
    output = args.output or ROOT / "eval-results" / ("review-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    if output.exists():
        raise ValueError(f"輸出目錄已存在：{output}")
    with tempfile.TemporaryDirectory(prefix="insight-review-") as temporary:
        temp = Path(temporary)
        _write_runtime_env(temp / "eval.env", args, temp / "data")
        from backend import config, llm

        status = llm.provider_status(api_configured=config.LLM_CONFIGURED)
        if not status.configured:
            raise RuntimeError(status.error or "模型尚未設定")
        workspace = Workspace(cases)
        for case in cases:
            label, reason = workspace.check_label(case)
            if label != case["label"]:
                raise ValueError(f"{case['id']} 標成 {case['label']}，但執行結果是 {label}：{reason}")
        output.mkdir(parents=True)
        jobs = [(case, repeat) for repeat in range(1, args.repeat + 1) for case in cases]

        def work(job):
            result = review(workspace, *job)
            print(f"[{job[1]}/{args.repeat}] {job[0]['id']}：{'放行' if result['approved'] else '擋下'}",
                  file=sys.stderr, flush=True)
            return result

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(work, jobs))
        llm.close_provider()
        metadata = {"created_at": datetime.now(UTC).isoformat(), "git_sha": git_sha, "git_dirty": git_dirty,
                    "backend": status.backend, "model": status.model, "effort": status.effort,
                    "repeat": args.repeat}
        (output / "results.json").write_text(json.dumps(
            {"schema_version": 1, "run": metadata, "summary": summarize(results), "results": results},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output / "report.md").write_text(report(metadata, cases, results), encoding="utf-8")
    return output


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    result.add_argument("--case", action="append", help="只執行指定案例，可重複傳入")
    result.add_argument("--repeat", type=int, default=1)
    result.add_argument("--workers", type=int, default=2, help="同時進行的審核數")
    result.add_argument("--output", type=Path)
    result.add_argument("--backend", choices=("openai", "codex"))
    result.add_argument("--model")
    result.add_argument("--effort")
    result.add_argument("--env-file", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    if args.repeat < 1 or args.workers < 1:
        raise SystemExit("--repeat 與 --workers 必須大於 0")
    output = run(args)
    print((output / "report.md").read_text(encoding="utf-8"))
    print(f"結果：{output}")


if __name__ == "__main__":
    main()
