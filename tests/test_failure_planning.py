"""Regression for the failed ai4i2020 cause analysis shown in the UI."""
import importlib
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend import agent, storage, workflow
from backend.models import (
    AnalysisIntent,
    AnalysisRequirement,
    ToolWorkflow,
)
from tests.test_app import wait_status

api_module = importlib.import_module("backend.app")


def cause_intent():
    return AnalysisIntent(goal="分析各種失敗原因", requirements=[
        AnalysisRequirement(id=f"r{i}", question=f"第 {i} 項必要原因分析", kind="comparison")
        for i in range(1, 5)])


def four_chart_proposal():
    return {"steps": [{"id": "counts", "tool": "group_count", "inputs": ["source"],
                       "parameters": {"by": ["failure"], "output": "n"}, "purpose": "計算事件數"}],
            "outputs": [{"source": "counts", "requirement_ids": [f"r{i}"], "title": f"分析 {i}",
                         "chart_type": "bar", "x": "failure", "y": "n"} for i in range(1, 5)],
            "explanation": "分析四個面向"}


def test_over_limit_workflow_message_is_actionable_but_keeps_diagnostics(monkeypatch):
    raw = four_chart_proposal()
    raw["outputs"] = raw["outputs"] * 3 + [raw["outputs"][0]]
    with pytest.raises(ValidationError) as error:
        ToolWorkflow.model_validate(raw)
    message = SimpleNamespace(usage_metadata={}, tool_calls=[{"name": "ToolWorkflow", "args": raw}])
    model = SimpleNamespace(invoke=lambda _: {"parsed": None, "raw": message,
                                              "parsing_error": error.value})
    model.with_structured_output = lambda *_args, **_kwargs: model
    monkeypatch.setattr(agent, "_model", lambda: model)
    with pytest.raises(agent.InvalidProposal) as result:
        agent._structured_call(ToolWorkflow, "規劃", {}, "failure_plan_test")
    assert "超過 12 張" in str(result.value)
    assert "pydantic.dev" not in str(result.value)
    assert result.value.proposal == raw
    assert result.value.diagnostics["schema_errors"][0]["loc"] == ("outputs",)


def test_invalid_total_join_has_clear_guidance():
    plan = four_chart_proposal()
    plan["outputs"] = plan["outputs"][:1]
    plan["steps"].append({"id": "total", "tool": "group_count", "inputs": ["source"],
                          "parameters": {"by": [], "output": "total_n"}, "purpose": "總筆數"})
    plan["steps"].append({"id": "bad_join", "tool": "join", "inputs": ["counts", "total"],
                          "parameters": {"on": None, "left_on": None, "right_on": None},
                          "purpose": "附加總計"})
    plan["outputs"][0]["source"] = "bad_join"
    parsed = ToolWorkflow.model_validate(plan)
    with pytest.raises(workflow.WorkflowValidationError) as error:
        workflow.validate_workflow(parsed, ["failure"], cause_intent())
    assert "缺少關聯欄位" in str(error.value)
    assert "broadcast" in str(error.value)
    assert "pydantic.dev" not in str(error.value)


def legacy_test_retry_feedback_includes_step_error_and_uncovered_requirement(monkeypatch):
    frame = pd.DataFrame({"failure": [0, 1, 1]})
    profile = storage.profile_frame(frame, "local", "local.csv", None)
    monkeypatch.setattr(agent, "get_dataset", lambda _: (frame, profile))
    plan = four_chart_proposal()
    plan["outputs"] = plan["outputs"][:3]
    plan["steps"].extend([
        {"id": "failed", "tool": "filter", "inputs": ["counts"],
         "parameters": {"filters": [{"column": "failure", "value": "1"}]}, "purpose": "只看失敗"},
        {"id": "total", "tool": "group_count", "inputs": ["source"],
         "parameters": {"by": [], "output": "n"}, "purpose": "全體總筆數"},
        {"id": "attach", "tool": "broadcast", "inputs": ["failed", "total"],
         "parameters": {}, "purpose": "附加全體總筆數"},
    ])
    state = {"dataset_id": "local", "dataset_version": 1, "intent": cause_intent().model_dump(),
             "workflow": plan, "issues": [], "attempts": []}
    result = agent.validate_node(state)
    messages = [issue["message"] for issue in result["issues"]]
    assert any("輸出欄位" in message and "attach" in message for message in messages)
    assert any("r4" in message and "尚未涵蓋" in message for message in messages)
    assert len(result["attempts"]) == 1
    assert result["attempts"][0]["workflow"] == plan


def test_failed_run_can_be_revised_without_losing_failure_record(monkeypatch):
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    monkeypatch.setattr(api_module, "DEMO_MODE", True)
    with TestClient(api_module.app) as client:
        data = client.post("/api/datasets", files={"file": (
            "failure-cause.csv", b"failure,value\n0,1\n1,2\n", "text/csv")}).json()
        session = client.post(f"/api/sessions?dataset_id={data['id']}").json()
        old = storage.create_run(session["id"], "分析失敗原因")
        storage.update_run(old, status="failed", error="先前的模型計畫未通過驗證")
        response = client.post(f"/api/runs/{old}/revise", json={
            "instructions": "優先分析不同失敗模式與製程條件的關聯"})
        assert response.status_code == 202, response.text
        new = wait_status(client, response.json()["id"], "awaiting_confirmation")
        assert new["status"] == "awaiting_confirmation", new.get("error")
        assert new["root_prompt"] == "分析失敗原因"
        assert storage.get_run(old)["status"] == "failed"


def failure_modes_intent():
    return AnalysisIntent(goal="分析各失敗模式與製程條件的關聯", requirements=[
        AnalysisRequirement(id="r1", question="TWF/HDF 各失敗模式與 Torque 的關聯", kind="relationship",
                            dimensions=["Type"], measures=["Torque"], filters=[
                                {"column": "TWF", "value": "1"}, {"column": "HDF", "value": "1"}]),
        AnalysisRequirement(id="r2", question="各失敗模式的條件分布", kind="distribution",
                            filters=[{"column": "TWF", "value": "1"}, {"column": "HDF", "value": "1"}]),
    ])


def failure_modes_frame():
    return pd.DataFrame({"Type": ["A", "A", "B", "B"], "TWF": [1, 0, 0, 1],
                         "HDF": [0, 1, 0, 1], "Torque": [10, 20, 30, 40],
                         "Wear": [1, 2, 3, 4]})






def test_wide_mean_chart_is_reshaped_to_real_y_and_series_columns():
    frame = failure_modes_frame()
    intent = failure_modes_intent()
    raw = {"steps": [{"id": "means", "tool": "aggregate", "inputs": ["source"],
                      "parameters": {"by": ["Type"], "metrics": [
                          {"column": "Torque", "operation": "mean", "output": "torque_mean"},
                          {"column": "Wear", "operation": "mean", "output": "wear_mean"}]},
                      "purpose": "平均製程條件"}],
           "outputs": [{"source": "means", "requirement_ids": ["r1", "r2"],
                        "title": "製程條件", "chart_type": "bar", "x": "Type", "series": "indicator"}],
           "explanation": "各 Type 的平均值"}
    repaired = workflow.repair_wide_aggregate_outputs(ToolWorkflow.model_validate(raw))
    assert [step.tool for step in repaired.steps] == ["aggregate", "melt"]
    chart = repaired.outputs[0]
    assert chart.source == repaired.steps[-1].id
    assert chart.x == "Type" and chart.series == "indicator" and chart.y == "metric_value"
    workflow.validate_workflow(repaired, list(frame.columns), intent)
    means, _ = workflow.apply_tool("aggregate", [frame], repaired.steps[0].parameters)
    long, _ = workflow.apply_tool("melt", [means], repaired.steps[1].parameters)
    assert long.set_index(["Type", "indicator"]).loc[("A", "torque_mean"), "metric_value"] == 15
    assert long.set_index(["Type", "indicator"]).loc[("B", "wear_mean"), "metric_value"] == 3.5




def test_output_validation_reports_independent_chart_errors_together():
    plan = ToolWorkflow.model_validate({
        "steps": [{"id": "counts", "tool": "group_count", "inputs": ["source"],
                   "parameters": {"by": ["failure"], "output": "n"}, "purpose": "計數"}],
        "outputs": [
            {"source": "counts", "requirement_ids": ["r1"], "title": "缺 Y",
             "chart_type": "bar", "x": "failure"},
            {"source": "counts", "requirement_ids": ["r2", "r3", "r4"], "title": "缺 series",
             "chart_type": "bar", "x": "failure", "y": "n", "series": "indicator"}],
        "explanation": "測試多圖錯誤"})
    with pytest.raises(workflow.WorkflowValidationError) as error:
        workflow.validate_workflow(plan, ["failure"], cause_intent())
    assert "outputs[0]" in str(error.value) and "outputs[1]" in str(error.value)
    assert len(error.value.diagnostics["output_errors"]) == 2
    assert error.value.diagnostics["output"]["title"] == "缺 Y"


