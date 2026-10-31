import json
import uuid
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import agent
from backend import workflow as tools
from backend.app import app
from backend.models import AgentReview, AnalysisIntent, AnalysisRequirement, ToolWorkflow
from backend.storage import profile_frame
from tests.test_app import wait_status


@pytest.fixture
def rate_case():
    frame = pd.DataFrame({"Type": ["A", "A", "B", "B"], "failure": [1, 0, 0, 0],
                          "heat": [1, 1, 1, 0], "other": [0, 0, 1, 1], "four": [1, 0, 1, 0]})
    indicators = list(frame.columns[1:])
    intent = AnalysisIntent(goal="各類別各不良比率", requirements=[AnalysisRequirement(
        id=name, question=f"各 Type 的 {name} 比率", kind="indicator_distribution",
        dimensions=["Type"], measures=[name], aggregation="sum", transform="rate") for name in indicators])
    workflow = ToolWorkflow.model_validate({"steps": [
        {"id": "totals", "tool": "group_count", "inputs": ["source"],
         "parameters": {"by": ["Type"], "output": "total"}, "purpose": "原始資料每組分母"},
        {"id": "events", "tool": "aggregate", "inputs": ["source"],
         "parameters": {"by": ["Type"], "metrics": [
             {"column": name, "operation": "sum", "output": name} for name in indicators]},
         "purpose": "各組各事件分子"},
        {"id": "long", "tool": "melt", "inputs": ["events"],
         "parameters": {"id_vars": ["Type"], "value_vars": indicators,
                        "variable": "indicator", "value": "events"}, "purpose": "將分子轉長表"},
        {"id": "combined", "tool": "join", "inputs": ["long", "totals"],
         "parameters": {"on": ["Type"]}, "purpose": "按組對齊分母"},
        {"id": "rates", "tool": "arithmetic", "inputs": ["combined"],
         "parameters": {"left": "events", "right": "total", "operation": "divide", "output": "rate", "scale": 100},
         "purpose": "各事件數除以原始組內筆數"},
    ], "outputs": [{"source": "rates", "requirement_ids": indicators, "title": "各類別不良比率",
                    "chart_type": "bar", "x": "Type", "y": "rate", "series": "indicator", "percent": True}],
        "explanation": "每個不良事件件數 ÷ Type 原始總筆數 × 100%；分母包含全部組內觀測，事件可重疊。"})
    return frame, intent, workflow


def approve(*_args):
    return AgentReview(approved=True, reason="分組與分母符合計畫")


def test_four_requirements_share_five_steps_and_one_chart(rate_case, monkeypatch, tmp_path):
    frame, intent, workflow = rate_case
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    tools.validate_workflow(workflow, list(frame.columns), intent)
    snapshots = []
    charts, _, report = tools.execute_workflow(frame, workflow, approve,
                                               lambda value: snapshots.append(json.loads(json.dumps(value))))
    assert len(charts) == 1 and len(report) == 5
    values = {(r["Type"], r["indicator"]): r["rate"] for r in charts[0].table}
    assert values[("A", "failure")] == 50
    assert values[("B", "failure")] == 0
    assert values[("A", "heat")] == 100
    assert values[("B", "heat")] == 50
    assert values[("B", "other")] == 100
    assert all(r["total"] == 2 for r in charts[0].table)
    assert all(r.status == "completed" and r.review.approved for r in report)
    assert [s[-1]["status"] for s in snapshots[:3]] == ["running", "reviewing", "completed"]
    exported = pd.read_csv(next(tmp_path.glob("chart-*.csv")))
    assert len(exported) == 8
    pd.testing.assert_frame_equal(frame, rate_case[0])


def test_rejected_intermediate_stops_before_dependents_and_export(rate_case, monkeypatch, tmp_path):
    frame, _, workflow = rate_case
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    reviewed = []
    reports = []

    def reject_second(step, _summary, _previous):
        reviewed.append(step.id)
        return AgentReview(approved=step.id != "events", reason="需要確認未知值的分母政策")

    with pytest.raises(ValueError, match="Agent 未確認步驟 events"):
        tools.execute_workflow(frame, workflow, reject_second, reports.append)
    assert reviewed == ["totals", "events"]
    assert reports[-1][-1]["status"] == "failed"
    assert not list(tmp_path.glob("chart-*.csv"))


@pytest.mark.parametrize("mutation,match", [
    (lambda w: w.steps[0].inputs.__setitem__(0, "rates"), "尚未執行"),
    (lambda w: setattr(w.steps[0], "id", "source"), "保留名稱"),
    (lambda w: w.steps[0].parameters.update(by=["missing"]), "不存在的欄位"),
    (lambda w: w.steps[0].parameters.update(expression="arbitrary code"), "Extra inputs"),
    (lambda w: w.outputs[0].requirement_ids.pop(), "未完整涵蓋"),
    (lambda w: setattr(w.outputs[0], "source", "source"), "計算結果"),
])
def test_structural_validation_rejects_invalid_dataflow(rate_case, mutation, match):
    frame, intent, workflow = rate_case
    mutation(workflow)
    with pytest.raises(ValueError, match=match):
        tools.validate_workflow(workflow, list(frame.columns), intent)


def test_duplicate_join_keys_cannot_inflate_counts():
    left = pd.DataFrame({"key": ["A"], "events": [1]})
    right = pd.DataFrame({"key": ["A", "A"], "total": [2, 2]})
    with pytest.raises(ValueError, match="唯一性"):
        tools.apply_tool("join", [left, right], {"on": ["key"]})


def test_zero_denominator_is_unknown_not_zero_percent():
    df = pd.DataFrame({"events": [0, 1, 1], "total": [0, 2, None]})
    out, notes = tools.apply_tool("arithmetic", [df], {
        "left": "events", "right": "total", "operation": "divide", "output": "rate", "scale": 100})
    assert pd.isna(out.rate.iloc[0]) and pd.isna(out.rate.iloc[2])
    assert out.rate.iloc[1] == 50 and notes
    assert "rate" not in df


def test_empty_numerator_left_join_and_fill_preserves_zero_event_groups():
    df = pd.DataFrame({"Type": ["A", "B"], "failure": [0, 0]})
    totals, _ = tools.apply_tool("group_count", [df], {"by": ["Type"], "output": "total"})
    matches, _ = tools.apply_tool("filter", [df], {"filters": [{"column": "failure", "value": "1"}]})
    numerator, _ = tools.apply_tool("group_count", [matches], {"by": ["Type"], "output": "events"})
    joined, _ = tools.apply_tool("join", [totals, numerator], {"on": ["Type"]})
    out, _ = tools.apply_tool("fill_null", [joined], {"columns": ["events"], "value": 0})
    assert out.events.tolist() == [0, 0] and out.total.tolist() == [1, 1]


def test_null_indicators_are_not_silently_filled():
    df = pd.DataFrame({"Type": ["A", "A", "B"], "flag": [None, None, 1]})
    result, notes = tools.apply_tool("aggregate", [df], {"by": ["Type"], "metrics": [
        {"column": "flag", "operation": "sum", "output": "events"}]})
    assert pd.isna(result.events.iloc[0]) and result.events.iloc[1] == 1
    assert notes


def test_share_and_growth_can_be_composed():
    df = pd.DataFrame({"month": [1, 2, 3], "sales": [10, 20, 30]})
    totals, _ = tools.apply_tool("aggregate", [df], {"by": [], "metrics": [
        {"column": "sales", "operation": "sum", "output": "total"}]})
    shared, _ = tools.apply_tool("broadcast", [df, totals], {})
    share, _ = tools.apply_tool("arithmetic", [shared], {
        "left": "sales", "right": "total", "operation": "divide", "output": "share", "scale": 100})
    assert share.share.sum() == pytest.approx(100)
    shifted, _ = tools.apply_tool("shift", [df], {"column": "sales", "by": [], "order_by": "month", "output": "previous"})
    delta, _ = tools.apply_tool("arithmetic", [shifted], {
        "left": "sales", "right": "previous", "operation": "subtract", "output": "delta"})
    growth, _ = tools.apply_tool("arithmetic", [delta], {
        "left": "delta", "right": "previous", "operation": "divide", "output": "growth", "scale": 100})
    assert pd.isna(growth.growth.iloc[0]) and growth.growth.iloc[1:].tolist() == [100, 50]


def test_resource_limit_checked_before_melt(monkeypatch):
    monkeypatch.setattr(tools, "MAX_ROWS", 3)
    with pytest.raises(ValueError, match="資源限制"):
        tools.apply_tool("melt", [pd.DataFrame({"a": [1, 2], "b": [3, 4]})],
                         {"id_vars": [], "value_vars": ["a", "b"]})


def test_raw_step_summary_has_no_observation_samples():
    summary = tools.table_summary(pd.DataFrame({"secret": ["not-for-model"]}), False)
    assert "not-for-model" not in json.dumps(summary)


def configure_agent(monkeypatch, rate_case):
    _frame, intent, workflow = rate_case
    monkeypatch.setattr(agent, "COMPOSABLE_TOOLS", True)
    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "_history", lambda _: [])
    calls = []

    def structured(schema, instruction, payload, metric):
        calls.append((schema, payload))
        if schema is AnalysisIntent:
            return intent
        if schema is ToolWorkflow:
            return workflow
        return approve()

    monkeypatch.setattr(agent, "_structured_call", structured)
    monkeypatch.setattr(agent, "_model", lambda: SimpleNamespace(invoke=lambda _: SimpleNamespace(
        content="已計算各類別不良比例。", usage_metadata={})))
    return calls


def legacy_test_graph_waits_for_human_then_reviews_every_tool_and_persists_report(rate_case, monkeypatch):
    frame, _, _ = rate_case
    calls = configure_agent(monkeypatch, rate_case)
    with TestClient(app) as client:
        dataset_id = client.post("/api/datasets", files={"file": (
            "workflow.csv", frame.to_csv(index=False).encode(), "text/csv")}).json()["id"]
        try:
            session_id = client.post(f"/api/sessions?dataset_id={dataset_id}").json()["id"]
            run_id = client.post("/api/runs", json={"session_id": session_id, "text": "各類別各不良比率"}).json()["id"]
            planned = wait_status(client, run_id, "awaiting_confirmation")
            assert planned["status"] == "awaiting_confirmation", planned
            assert len(planned["plan"]["charts"]) == 1
            assert len(planned["plan"]["intent"]["requirements"]) == 4
            assert not planned.get("execution_report") and planned["result"] is None
            assert [schema for schema, _ in calls] == [AnalysisIntent, ToolWorkflow, AgentReview]
            client.post(f"/api/runs/{run_id}/confirm", json={"approved": True})
            result = wait_status(client, run_id, "completed")
            assert result["status"] == "completed", result
            assert len(result["execution_report"]) == 6
            assert result["execution_report"][-1]["tool"] == "final_review"
            assert result["execution_report"] == result["result"]["execution_report"]
            assert len([c for c in calls if c[0] is AgentReview]) == 7
            chart = result["result"]["charts"][0]
            assert client.get(f"/api/runs/{run_id}/charts/{chart['id']}.csv").status_code == 200
            assert client.get(f"/api/runs/{run_id}/report.html").status_code == 200
        finally:
            client.delete(f"/api/datasets/{dataset_id}")


def legacy_test_plan_review_feedback_reaches_next_attempt_without_computing(rate_case, monkeypatch):
    frame, intent, workflow = rate_case
    configure_agent(monkeypatch, rate_case)
    monkeypatch.setattr(agent, "get_dataset", lambda _: (frame, profile_frame(frame, "test", "test", None)))
    seen = []
    reviews = 0

    def structured(schema, _instruction, payload, _metric):
        nonlocal reviews
        if schema is AnalysisIntent:
            return intent
        if schema is ToolWorkflow:
            seen.append(payload)
            candidate = workflow.model_copy(deep=True)
            if len(seen) == 2:
                candidate.explanation += " 已確認使用原始資料分母。"
            return candidate
        reviews += 1
        return AgentReview(approved=reviews > 1, reason="請明確說明原始資料分母")

    monkeypatch.setattr(agent, "_structured_call", structured)
    monkeypatch.setattr(tools, "apply_tool", lambda *_: pytest.fail("不得在確認前計算"))
    run_id = uuid.uuid4().hex
    try:
        state = agent.start_run(run_id, "s", "test", "各類別各不良比率")
        assert state["__interrupt__"] and len(state["attempts"]) == 2
        assert "原始資料分母" in seen[1]["previous_attempts"][0]["issues"][0]["message"]
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


def legacy_test_unresolved_plan_stops_at_budget_without_claiming_missing_tool(rate_case, monkeypatch):
    frame, intent, workflow = rate_case
    configure_agent(monkeypatch, rate_case)
    monkeypatch.setattr(agent, "get_dataset", lambda _: (frame, profile_frame(frame, "test", "test", None)))

    def structured(schema, *_args):
        if schema is AnalysisIntent:
            return intent
        if schema is ToolWorkflow:
            return workflow
        return AgentReview(approved=False, reason="不符合指定分母")

    monkeypatch.setattr(agent, "_structured_call", structured)
    run_id = uuid.uuid4().hex
    try:
        state = agent.start_run(run_id, "s", "test", "各類別各不良比率")
        assert len(state["attempts"]) == 3 and "failure" in state
        assert "工具能力不足" not in state["failure"]
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


@pytest.mark.parametrize("action", ["reject", "version_change", "review_error"])
def legacy_test_confirmation_and_review_fail_closed(rate_case, monkeypatch, action):
    frame, _, _ = rate_case
    configure_agent(monkeypatch, rate_case)
    original = agent._structured_call

    def structured(schema, instruction, payload, metric):
        if payload.get("stage") == "after_step":
            if action == "review_error":
                raise RuntimeError("審核模型暫時無法連線")
            return AgentReview(approved=False, reason="中間結果與需求不符")
        return original(schema, instruction, payload, metric)

    monkeypatch.setattr(agent, "_structured_call", structured)
    with TestClient(app) as client:
        dataset_id = client.post("/api/datasets", files={"file": (
            "workflow-failed.csv", frame.to_csv(index=False).encode(), "text/csv")}).json()["id"]
        try:
            session_id = client.post(f"/api/sessions?dataset_id={dataset_id}").json()["id"]
            run_id = client.post("/api/runs", json={"session_id": session_id, "text": "各類別各不良比率"}).json()["id"]
            assert wait_status(client, run_id, "awaiting_confirmation")["status"] == "awaiting_confirmation"
            if action == "version_change":
                client.patch(f"/api/datasets/{dataset_id}/role", json={"column": "failure", "role": "category"})
            client.post(f"/api/runs/{run_id}/confirm", json={"approved": True})
            failed = wait_status(client, run_id, "failed")
            assert failed["status"] == "failed" and failed["result"] is None
            if action == "version_change":
                assert "已變更" in failed["error"] and not failed["execution_report"]
            else:
                assert len(failed["execution_report"]) == 1
                assert failed["execution_report"][0]["status"] == "failed"
        finally:
            client.delete(f"/api/datasets/{dataset_id}")


def legacy_test_cancelled_composed_plan_never_runs_tools(rate_case, monkeypatch):
    frame, _, _ = rate_case
    configure_agent(monkeypatch, rate_case)
    monkeypatch.setattr(agent, "get_dataset", lambda _: (frame, profile_frame(frame, "test", "test", None)))
    monkeypatch.setattr(tools, "apply_tool", lambda *_: pytest.fail("取消後不應執行工具"))
    run_id = uuid.uuid4().hex
    try:
        agent.start_run(run_id, "s", "test", "各類別各不良比率")
        state = agent.resume_run(run_id, False)
        assert state["approved"] is False and "result" not in state
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


def legacy_test_intermediate_review_scopes_pending_operations_to_final_review(rate_case, monkeypatch):
    _frame, intent, workflow = rate_case
    captured = []

    def structured(schema, instruction, payload, _metric):
        captured.append((instruction, payload))
        return approve()

    monkeypatch.setattr(agent, "_structured_call", structured)
    state = {"prompt": intent.goal, "intent": intent.model_dump()}
    step = workflow.steps[1]
    review = agent._review_workflow(state, workflow, stage="after_step", step=step.model_dump(),
                                   summary={"rows": 2}, previous=[{"step_id": "totals"}])
    assert review.approved
    instruction, payload = captured[0]
    assert payload["execution_context"] == {
        "completed_steps": ["totals"], "current_step": "events",
        "pending_steps": ["long", "combined", "rates"], "final_review_pending": True}
    assert "不得以無法確認未來結果" in instruction
    assert "事件分子" in instruction and "此步可交給下一步" in instruction
    agent._review_workflow(state, workflow, stage="after_workflow", outputs=[], previous=[])
    assert "所有計算步驟已完成" in captured[1][0]
    assert "result_limitations" in captured[1][0]
    assert "execution_context" not in captured[1][1]


@pytest.mark.parametrize("outcome", ["approve", "reject", "error"])
def test_final_review_runs_after_all_steps_and_gates_export(rate_case, monkeypatch, tmp_path, outcome):
    frame, _, workflow = rate_case
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    seen = []
    reports = []

    def local_review(step, summary, previous):
        seen.append(step.id)
        assert set(summary["inputs"]) == set(step.inputs)
        if "source" in summary["inputs"]:
            assert "sample" not in summary["inputs"]["source"]
        return approve()

    def final_review(outputs, previous):
        assert seen == [s.id for s in workflow.steps]
        assert all(item["status"] == "completed" for item in previous)
        assert outputs[0]["result"]["rows"] == 8
        assert "rate" in {c["name"] for c in outputs[0]["result"]["columns"]}
        assert not list(tmp_path.glob("chart-*.csv"))
        if outcome == "error":
            raise RuntimeError("最終審核連線失敗")
        return AgentReview(approved=outcome == "approve", reason="核對最終分母及需求覆蓋")

    if outcome == "approve":
        charts, _, report = tools.execute_workflow(frame, workflow, local_review, reports.append,
                                                   final_review=final_review)
        assert len(charts) == 1 and report[-1].tool == "final_review"
        assert reports[-1][-1]["status"] == "completed"
    else:
        with pytest.raises((ValueError, RuntimeError), match="最終"):
            tools.execute_workflow(frame, workflow, local_review, reports.append, final_review=final_review)
        assert reports[-1][-1]["tool"] == "final_review"
        assert reports[-1][-1]["status"] == "failed"
        assert not list(tmp_path.glob("chart-*.csv"))


def test_missing_indicator_diagnostic_includes_source_schema_and_repair(rate_case):
    frame, intent, workflow = rate_case
    workflow.outputs[0].source = "events"
    with pytest.raises(tools.WorkflowValidationError) as failure:
        tools.validate_workflow(workflow, list(frame.columns), intent)
    assert "outputs[0]" in str(failure.value) and "melt" in str(failure.value)
    assert failure.value.diagnostics["tables"]["events"] == sorted(frame.columns)
    assert failure.value.diagnostics["output"]["series"] == "indicator"


def test_join_conflict_diagnostic_names_columns_and_step(rate_case):
    frame, intent, workflow = rate_case
    workflow.steps[3].inputs = ["totals", "totals"]
    with pytest.raises(tools.WorkflowValidationError) as failure:
        tools.validate_workflow(workflow, list(frame.columns), intent)
    assert "combined (join)" in str(failure.value)
    assert "同名非鍵欄位：total" in str(failure.value)
    assert failure.value.diagnostics["input_columns"] == {"totals": ["Type", "total"]}


def test_checked_example_handles_six_rates_without_invented_columns(monkeypatch, tmp_path):
    frame = pd.DataFrame({"Type": ["H", "L", "L", "M"],
                          **{f"flag{i}": [0, 1, 0, 1] for i in range(6)}})
    intent = AnalysisIntent(goal="各類別的各個不良的比率", requirements=[AnalysisRequirement(
        id=f"r{i}", question=f"flag{i} 比率", kind="comparison", dimensions=["Type"],
        aggregation="count", transform="rate", rate_filter={"column": f"flag{i}", "value": "1"}) for i in range(6)])
    workflow = tools.rate_workflow_example(intent, frame)
    assert workflow is not None and len(workflow.steps) == 5
    assert len(workflow.outputs[0].requirement_ids) == 6
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    charts, _, _ = tools.execute_workflow(frame, workflow, approve)
    assert len(charts[0].table) == 18
    for row in charts[0].table:
        assert row["rate_percent"] == {"H": 0, "L": 50, "M": 100}[row["Type"]]
    frame.loc[0, "flag0"] = float("nan")
    assert tools.rate_workflow_example(intent, frame) is None


def legacy_test_invalid_plan_and_column_trace_are_passed_to_next_model_attempt(rate_case, monkeypatch):
    frame, intent, workflow = rate_case
    configure_agent(monkeypatch, rate_case)
    monkeypatch.setattr(agent, "get_dataset", lambda _: (frame, profile_frame(frame, "test", "test", None)))
    bad = workflow.model_copy(deep=True)
    bad.steps[-1].inputs = ["combined", "combined"]
    planning_payloads = []

    def structured(schema, _instruction, payload, _metric):
        if schema is AnalysisIntent:
            return intent
        if schema is ToolWorkflow:
            planning_payloads.append(payload)
            return bad if len(planning_payloads) == 1 else workflow
        return approve()

    monkeypatch.setattr(agent, "_structured_call", structured)
    run_id = uuid.uuid4().hex
    try:
        state = agent.start_run(run_id, "s", "test", intent.goal)
        assert state["__interrupt__"] and len(state["attempts"]) == 2
        previous = planning_payloads[1]["previous_attempts"][0]
        assert previous["workflow"] == bad.model_dump()
        assert previous["diagnostics"]["step"]["id"] == "rates"
        assert "total" in previous["diagnostics"]["tables"]["combined"]
        assert planning_payloads[1]["validated_example"] is not None
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


def test_structured_parsing_error_preserves_field_details_and_candidate(monkeypatch):
    from pydantic import ValidationError

    invalid = {"steps": [], "outputs": [], "explanation": "test"}
    try:
        ToolWorkflow.model_validate(invalid)
    except ValidationError as exc:
        parsing_error = exc
    raw = SimpleNamespace(usage_metadata={}, tool_calls=[{"name": "ToolWorkflow", "args": invalid}])
    model = SimpleNamespace(invoke=lambda _: {"parsed": None, "raw": raw, "parsing_error": parsing_error})
    model.with_structured_output = lambda *_args, **_kwargs: model
    monkeypatch.setattr(agent, "_model", lambda: model)
    with pytest.raises(agent.InvalidProposal) as failure:
        agent._structured_call(ToolWorkflow, "plan", {}, "test_workflow_schema")
    assert failure.value.proposal == invalid
    assert any("steps" in error["loc"] for error in failure.value.diagnostics["schema_errors"])
