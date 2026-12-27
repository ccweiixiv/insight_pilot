import uuid
from types import SimpleNamespace
from typing import get_args

import pandas as pd
import pytest
from fastapi import HTTPException

from backend import agent, contract_pipeline
from backend import app as app_module
from backend.models import (
    AgentReview,
    ConfirmRequest,
    DagIntentResponse,
    ToolWorkflow,
    UnsupportedMethod,
)
from backend.storage import profile_frame
from backend.workflow import validate_workflow
from scripts.run_evals import classify_outcome


def intent_response():
    return DagIntentResponse.model_validate({"intent": {
        "goal": "各組平均值",
        "requirements": [{"id": "q1", "question": "各組平均值", "sources": ["source"],
                          "required_columns": ["group", "value"], "calculation": "按 group 計算 value 平均"}],
    }})


def workflow():
    return ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [{"id": "summary", "tool": "aggregate", "inputs": ["source"],
                   "parameters": {"by": ["group"], "metrics": [
                       {"column": "value", "operation": "mean", "output": "mean_value"}]},
                   "purpose": "按組計算平均值"}],
        "outputs": [{"source": "summary", "requirement_ids": ["q1"], "title": "各組平均值",
                     "chart_type": "bar", "x": "group", "y": "mean_value"}],
        "explanation": "排除 value 缺值後按 group 計算平均值。",
    })


def test_prepare_generates_v2_dag_without_contract_compiler(monkeypatch):
    frame = pd.DataFrame({"group": ["A", "A", "B"], "value": [1.0, 3.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    calls = []

    def structured(schema, _instruction, payload, _metric):
        calls.append((schema, payload))
        if schema is DagIntentResponse:
            return intent_response()
        if schema is ToolWorkflow:
            return workflow()
        raise AssertionError(f"不應呼叫 {schema}")

    reviewed = []

    def review(state, candidate, **extra):
        reviewed.append((state, candidate, extra))
        return AgentReview(approved=True, reason="需求、公式與輸出一致")

    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "各組平均值"}, structured, review, [],
    )
    assert result["plan"]["workflow"]["workflow_version"] == 2
    assert result["plan"]["compiler_version"] == 0
    assert [schema for schema, _ in calls] == [DagIntentResponse, ToolWorkflow]
    assert reviewed[0][2]["stage"] == "before_confirmation"
    assert all("contracts" not in payload.get("intent", {}) for _, payload in calls)


@pytest.mark.parametrize(("values", "asks"), [([1.0, 2.0], False), ([0.0, 2.0], True)])
def test_a_question_about_the_data_is_asked_only_when_the_data_raises_it(monkeypatch, values, asks):
    frame = pd.DataFrame({"group": ["A", "B"], "value": values})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    review = AgentReview.model_validate({
        "approved": False, "reason": "未定義 value 為 0 的處理方式", "target": "clarification",
        "clarification_question": "value 為 0 時怎麼處理？", "clarification_options": ["排除", "留空"],
        "data_concerns": [{"source": "source", "kind": "rows_match",
                           "conditions": [{"column": "value", "op": "eq", "value": "0"}]}]})
    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "各組平均值"},
        lambda schema, *_: intent_response() if schema is DagIntentResponse else workflow(),
        lambda *_args, **_extra: review, [])
    assert bool(result.get("clarification")) is asks
    assert ("plan" in result) is not asks


@pytest.mark.parametrize(("failures", "broken", "calls", "attempts"), [
    (1, True, 2, 1), (2, True, 3, 2), (1, False, 2, 2)])
def test_a_reply_that_is_not_json_is_asked_again_once(monkeypatch, failures, broken, calls, attempts):
    frame = pd.DataFrame({"group": ["A", "B"], "value": [1.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    seen = []

    def structured(schema, *_):
        if schema is DagIntentResponse:
            return intent_response()
        seen.append(schema)
        if len(seen) <= failures:
            raise agent.InvalidProposal("格式無效", diagnostics={"schema_errors": [], "broken_json": broken})
        return workflow()

    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "各組平均值"}, structured,
        lambda *_args, **_extra: AgentReview(approved=True, reason="符合"), [])
    assert "plan" in result and len(seen) == calls and len(result["attempts"]) == attempts


@pytest.mark.parametrize("listed", ["mean_value", "source::mean_value"])
def test_a_named_output_is_not_taken_for_a_source_column(monkeypatch, listed):
    frame = pd.DataFrame({"group": ["A", "B"], "value": [1.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    response = intent_response()
    response.intent.requirements[0].required_columns = ["group", "value", listed, "typo"]
    response.intent.requirements[0].output_columns = ["group", "mean_value"]
    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "各組平均值，欄名 group、mean_value"},
        lambda schema, *_: response if schema is DagIntentResponse else workflow(),
        lambda *_args, **_extra: AgentReview(approved=True, reason="符合"), [])
    # A name that is neither in the data nor asked for as output stays, for the planner to report.
    assert result["intent"]["requirements"][0]["required_columns"] == ["group", "value", "typo"]
    assert result["intent"]["assumptions"] == ["來源沒有 mean_value 欄位；這是使用者要的輸出，依問題的說明從現有欄位計算。"]


def test_prepare_returns_multiple_structured_clarification_questions(monkeypatch):
    frame = pd.DataFrame({"period": ["2025Q1"], "value": [1.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))

    def structured(schema, _instruction, _payload, _metric):
        assert schema is DagIntentResponse
        return DagIntentResponse(
            clarification="請確認期間與缺值政策？",
            clarification_options=["使用預設", "自行定義"],
            clarification_questions=[
                {"question": "2025Q1 代表會計季還是曆年季？", "options": ["會計季", "曆年季"]},
                {"question": "缺值如何處理？", "options": ["排除缺值", "缺值視為零"]},
            ],
        )

    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "比較每季數值"}, structured,
        lambda *_args, **_kwargs: AgentReview(approved=True, reason="不應執行"), [],
    )
    assert result["clarification"] == "2025Q1 代表會計季還是曆年季？\n缺值如何處理？"
    assert result["clarification_questions"] == [
        {"question": "2025Q1 代表會計季還是曆年季？", "options": ["會計季", "曆年季"]},
        {"question": "缺值如何處理？", "options": ["排除缺值", "缺值視為零"]},
    ]
    assert result["clarification_options"] == []


def test_intent_schema_failure_retries_with_proposal_and_diagnostics(monkeypatch):
    frame = pd.DataFrame({"group": ["A", "B"], "value": [1.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    intent_payloads = []

    def structured(schema, _instruction, payload, _metric):
        if schema is DagIntentResponse:
            intent_payloads.append(payload)
            if len(intent_payloads) == 1:
                raise agent.InvalidProposal(
                    "intent 與 clarification 必須提供其中一個",
                    proposal={"intent": None, "clarification": None},
                    diagnostics={"schema_errors": [{"loc": (), "msg": "必須二選一"}]},
                )
            return intent_response()
        if schema is ToolWorkflow:
            return workflow()
        raise AssertionError(schema)

    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "依原問題重新規劃"}, structured,
        lambda *_args, **_kwargs: AgentReview(approved=True, reason="整體符合需求"), [],
    )
    assert result["plan"]["workflow"]["workflow_version"] == 2
    assert len(result["intent_attempts"]) == 2
    assert result["intent_attempts"][0]["proposal"] == {"intent": None, "clarification": None}
    assert intent_payloads[1]["feedback"][0]["stage"] == "intent"
    assert intent_payloads[1]["previous_intent_attempts"][0]["diagnostics"]["schema_errors"]


def test_workflow_schema_failure_retries_with_proposal_and_diagnostics(monkeypatch):
    frame = pd.DataFrame({"group": ["A", "B"], "value": [1.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    workflow_payloads = []

    def structured(schema, _instruction, payload, _metric):
        if schema is DagIntentResponse:
            return intent_response()
        if schema is ToolWorkflow:
            workflow_payloads.append(payload)
            if len(workflow_payloads) == 1:
                raise agent.InvalidProposal(
                    "steps.0.parameters（case_when 參數格式不符）",
                    proposal={"workflow_version": 2, "steps": [{"tool": "derive"}]},
                    diagnostics={"schema_errors": [{"loc": ("steps", 0, "parameters")}]},
                )
            return workflow()
        raise AssertionError(schema)

    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "各組平均值"}, structured,
        lambda *_args, **_kwargs: AgentReview(approved=True, reason="整體符合需求"), [],
    )
    assert result["plan"]["workflow"]["workflow_version"] == 2
    first = result["attempts"][0]
    assert first["diagnostics"]["proposal"]["steps"][0]["tool"] == "derive"
    assert first["diagnostics"]["schema"]["schema_errors"][0]["loc"] == (
        "steps", 0, "parameters"
    )
    assert workflow_payloads[1]["previous_attempts"][0]["diagnostics"] == first["diagnostics"]


def test_plan_review_rejection_retries_the_v2_dag_without_execution(monkeypatch):
    frame = pd.DataFrame({"group": ["A", "B"], "value": [1.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    workflow_payloads = []
    reviews = []

    def structured(schema, _instruction, payload, _metric):
        if schema is DagIntentResponse:
            return intent_response()
        if schema is ToolWorkflow:
            workflow_payloads.append(payload)
            return workflow()
        raise AssertionError(schema)

    def review(_state, _candidate, **_extra):
        reviews.append(True)
        return AgentReview(
            approved=len(reviews) > 1,
            reason="第一次缺少具體缺值政策，第二次已完整",
            target="workflow",
            requirement_id="q1",
        )

    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "各組平均值"}, structured, review, [],
    )

    assert result["plan"]["workflow"]["workflow_version"] == 2
    assert len(result["attempts"]) == 2
    assert result["attempts"][0]["issues"][0]["code"] == "semantic_review"
    assert workflow_payloads[1]["feedback"][0]["requirement_id"] == "q1"


def test_capability_diagnosis_runs_once_only_after_bounded_failures(monkeypatch):
    frame = pd.DataFrame({"group": ["A"], "value": [1.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    attempts = 0
    diagnoses = 0
    diagnosis_prompt = {}

    def structured(schema, instruction, payload, _metric):
        nonlocal attempts, diagnoses
        if schema is DagIntentResponse:
            return intent_response()
        if schema is ToolWorkflow:
            attempts += 1
            candidate = workflow()
            candidate.steps[0].parameters["by"] = ["missing"]
            return candidate
        diagnoses += 1
        diagnosis_prompt.update(instruction=instruction, payload=payload)
        return contract_pipeline.CapabilityDiagnosis(
            missing_capability=False, composition=["aggregate"], reason="可由 aggregate 完成",
        )

    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "各組平均值"}, structured,
        lambda *_args, **_kwargs: AgentReview(approved=True, reason="不會到此"), [],
    )
    # The identical DAG and identical error stop the retry loop early.
    assert attempts == 2
    assert diagnoses == 1
    assert "圖表與 table" in diagnosis_prompt["instruction"]
    assert "output_capabilities" in diagnosis_prompt["payload"]
    assert "line" in diagnosis_prompt["payload"]["output_capabilities"]["properties"]["chart_type"]["enum"]
    assert "工具目錄缺少" not in result["failure"]
    assert result["attempts"][-1]["issues"][0]["kind"] == "invalid_plan"


def test_old_pending_plan_must_replan_before_confirmation(monkeypatch):
    monkeypatch.setattr(app_module, "get_run", lambda _id: {
        "status": "awaiting_confirmation", "plan": {"workflow": {"workflow_version": 1}},
    })
    monkeypatch.setattr(app_module, "claim_confirmation",
                        lambda *_args: pytest.fail("舊計畫不可被 claim"))
    with pytest.raises(HTTPException) as exc:
        app_module.confirm("old-run", ConfirmRequest(approved=True))
    assert exc.value.status_code == 409


def test_graph_reaches_confirmation_and_executes_fixed_v2_dag(monkeypatch):
    frame = pd.DataFrame({"group": ["A", "A", "B"], "value": [1.0, 3.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "get_dataset", lambda _id: (frame, profile))
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    monkeypatch.setattr(contract_pipeline, "update_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agent, "update_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agent, "_history", lambda _id: [])
    calls = []

    def structured(schema, *_args):
        calls.append(schema)
        if schema is DagIntentResponse:
            return intent_response()
        if schema is ToolWorkflow:
            return workflow()
        if schema is AgentReview:
            return AgentReview(approved=True, reason="整體符合需求")
        raise AssertionError(schema)

    monkeypatch.setattr(agent, "_structured_call", structured)
    monkeypatch.setattr(agent, "_model", lambda: SimpleNamespace(invoke=lambda _prompt: SimpleNamespace(
        content="A組平均2，B組平均2。", usage_metadata={})))
    run_id = uuid.uuid4().hex
    try:
        planned = agent.start_run(run_id, "session", "dataset", "各組平均值")
        assert planned["__interrupt__"]
        assert planned["plan"]["workflow"]["workflow_version"] == 2
        assert calls == [DagIntentResponse, ToolWorkflow, AgentReview]
        completed = agent.resume_run(run_id, True)
        assert completed["result"]["charts"][0]["table"] == [
            {"group": "A", "mean_value": 2.0}, {"group": "B", "mean_value": 2.0},
        ]
        assert calls.count(AgentReview) == 2  # plan-wide and final-wide only
        assert len(completed["result"]["execution_report"]) == 2
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


def _configured_v2_graph(monkeypatch, *, profile_version=1):
    frame = pd.DataFrame({"group": ["A", "A", "B"], "value": [1.0, 3.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    profile.version = profile_version
    current = {"profile": profile}
    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "get_dataset", lambda _id: (frame, current["profile"]))
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, current["profile"]))
    monkeypatch.setattr(contract_pipeline, "update_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agent, "update_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agent, "_history", lambda _id: [])

    def structured(schema, *_args):
        if schema is DagIntentResponse:
            return intent_response()
        if schema is ToolWorkflow:
            return workflow()
        if schema is AgentReview:
            return AgentReview(approved=True, reason="整體符合需求")
        raise AssertionError(schema)

    monkeypatch.setattr(agent, "_structured_call", structured)
    monkeypatch.setattr(agent, "_model", lambda: SimpleNamespace(invoke=lambda _prompt: SimpleNamespace(
        content="完成。", usage_metadata={})))
    return current


def test_cancelled_v2_plan_never_executes_tools(monkeypatch):
    _configured_v2_graph(monkeypatch)
    monkeypatch.setattr(agent, "execute_workflow", lambda *_args, **_kwargs: pytest.fail("取消後不得執行工具"))
    run_id = uuid.uuid4().hex
    try:
        planned = agent.start_run(run_id, "session", "dataset", "各組平均值")
        assert planned["__interrupt__"]
        cancelled = agent.resume_run(run_id, False)
        assert cancelled["approved"] is False
        assert "result" not in cancelled
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


def test_v2_plan_rejects_source_version_change_before_execution(monkeypatch):
    current = _configured_v2_graph(monkeypatch)
    run_id = uuid.uuid4().hex
    try:
        planned = agent.start_run(run_id, "session", "dataset", "各組平均值")
        assert planned["__interrupt__"]
        changed = current["profile"].model_copy(update={"version": 2})
        current["profile"] = changed
        with pytest.raises(ValueError, match="欄位型別已變更"):
            agent.resume_run(run_id, True)
    finally:
        agent.graph.checkpointer.delete_thread(run_id)


UNSUPPORTED = {"methods": ["預測未來數值"], "reason": "資料只包含到 2025 年 6 月。",
               "alternatives": ["各產品 4 到 6 月的平均每月營收"]}


def test_unsupported_request_stops_before_planning_and_offers_alternatives(monkeypatch):
    frame = pd.DataFrame({"month": ["2025-05", "2025-06"], "revenue": [1.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    calls = []

    def structured(schema, _instruction, _payload, _metric):
        calls.append(schema)
        return DagIntentResponse.model_validate({"unsupported": UNSUPPORTED})

    def review(*_args, **_kwargs):
        raise AssertionError("不應進入審核")

    result = contract_pipeline.prepare(
        {"dataset_id": "dataset", "prompt": "下一季營收大概會是多少？"}, structured, review, [])
    assert calls == [DagIntentResponse]
    assert "plan" not in result and "clarification" not in result
    assert result["failure"] == ("目前系統不支援：預測未來數值。資料只包含到 2025 年 6 月。"
                                 "\n可以改問：\n- 各產品 4 到 6 月的平均每月營收")
    issue = result["attempts"][-1]["issues"][0]
    assert (issue["kind"], issue["stage"]) == ("missing_tool", "intent")
    assert classify_outcome({"status": "failed", "planning_report": {"attempts": result["attempts"]}}) == "unsupported"


@pytest.mark.parametrize("extra", [
    intent_response().model_dump(exclude={"unsupported"}),
    {"clarification_questions": [{"question": "用哪種方法？", "options": ["平均", "趨勢"]}]},
])
def test_unsupported_cannot_be_combined_with_another_answer(extra):
    with pytest.raises(ValueError, match="只能提供其中一個"):
        DagIntentResponse.model_validate({**extra, "unsupported": UNSUPPORTED})


def test_intent_response_needs_an_answer():
    with pytest.raises(ValueError, match="必須提供其中一個"):
        DagIntentResponse()


@pytest.mark.parametrize("methods", [
    ["唯一性與非空驗證"],
    ["預測未來數值", "依驗證結果條件式顯示"],
    [],
])
def test_intent_step_can_only_refuse_the_four_missing_methods(methods):
    with pytest.raises(ValueError, match="methods"):
        DagIntentResponse.model_validate({"unsupported": {**UNSUPPORTED, "methods": methods}})


@pytest.mark.parametrize("method", get_args(UnsupportedMethod))
def test_every_refusable_method_is_named_in_the_intent_rules(method):
    assert DagIntentResponse.model_validate({"unsupported": {**UNSUPPORTED, "methods": [method]}})
    assert method in contract_pipeline.INTENT_RULES


def named_workflow(rename):
    data = workflow().model_dump()
    data["steps"].append({"id": "named", "tool": "project", "inputs": ["summary"],
                          "parameters": {"columns": ["group", "mean_value"], "rename": rename}, "purpose": "改名"})
    data["outputs"] = [{"source": "named", "requirement_ids": ["q1"], "title": "各組平均值",
                        "chart_type": "table", "x": rename.get("group", "group")}]
    return ToolWorkflow.model_validate(data)


def plan_with_names(monkeypatch, names, plans, prompt):
    frame = pd.DataFrame({"group": ["A", "A", "B"], "value": [1.0, 3.0, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    remaining, reviewed = list(plans), []

    def structured(schema, _instruction, _payload, _metric):
        if schema is DagIntentResponse:
            response = intent_response()
            response.intent.requirements[0].output_columns = names
            return response
        return remaining.pop(0)

    def review(_state, candidate, **_extra):
        reviewed.append(candidate)
        return AgentReview(approved=True, reason="一致")

    return contract_pipeline.prepare({"dataset_id": "dataset", "prompt": prompt}, structured, review, []), reviewed


def test_plan_without_the_requested_column_names_is_replanned_before_review(monkeypatch):
    good = named_workflow({"mean_value": "average"})
    result, reviewed = plan_with_names(monkeypatch, ["group", "average"], [workflow(), good],
                                       "各組平均值，輸出欄名用 group、average")
    issue = result["attempts"][0]["issues"][0]["message"]
    assert "缺少使用者指定的欄名：average" in issue and "mean_value" in issue
    assert reviewed == [good]
    assert result["plan"]["intent"]["requirements"][0]["output_columns"] == ["group", "average"]


def test_column_names_the_user_never_wrote_are_not_enforced(monkeypatch):
    result, reviewed = plan_with_names(monkeypatch, ["組別", "avg"], [workflow()], "各組平均值")
    assert len(reviewed) == 1
    assert result["plan"]["intent"]["requirements"][0]["output_columns"] == []


def test_column_names_added_in_a_revision_are_enforced(monkeypatch):
    prompt = "原始需求：各組平均值\n修改紀錄（依時間順序，後面的要求優先）：\n1. 欄名改用 組別、平均"
    good = named_workflow({"group": "組別", "mean_value": "平均"})
    result, reviewed = plan_with_names(monkeypatch, ["組別", "平均"], [workflow(), good], prompt)
    assert len(result["attempts"]) == 2 and reviewed == [good]


def test_a_source_prefix_does_not_satisfy_a_requested_name():
    plan = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [{"id": "s", "tool": "sort", "inputs": ["data_1"],
                   "parameters": {"by": ["data_1::region"]}, "purpose": "排序"}],
        "outputs": [{"source": "s", "requirement_ids": ["q1"], "title": "表", "chart_type": "table",
                     "x": "data_1::region"}], "explanation": "排序"})
    intent = intent_response().intent
    validate_workflow(plan, {"data_1": ["data_1::region"]}, intent)
    intent.requirements[0].output_columns = ["region"]
    with pytest.raises(ValueError, match="缺少使用者指定的欄名：region"):
        validate_workflow(plan, {"data_1": ["data_1::region"]}, intent)


def test_columns_created_from_data_by_a_pivot_are_not_judged_before_execution():
    plan = ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [{"id": "wide", "tool": "reshape", "inputs": ["source"], "purpose": "轉寬表",
                   "parameters": {"operation": "pivot", "index": ["group"], "columns": "status", "values": "value"}}],
        "outputs": [{"source": "wide", "requirement_ids": ["q1"], "title": "表", "chart_type": "table",
                     "x": "group"}], "explanation": "轉寬表"})
    intent = intent_response().intent
    intent.requirements[0].output_columns = ["group", "paid", "refunded"]
    validate_workflow(plan, {"source": ["group", "status", "value"]}, intent)


def test_a_short_null_check_does_not_cost_a_planning_attempt(monkeypatch):
    frame = pd.DataFrame({"group": ["A", "A", "B"], "value": [1.0, None, 2.0]})
    profile = profile_frame(frame, "dataset", "data.csv", None)
    monkeypatch.setattr(contract_pipeline, "get_dataset", lambda _id: (frame, profile))
    data = workflow().model_dump()
    data["steps"].insert(0, {"id": "known", "tool": "filter", "inputs": ["source"], "purpose": "排除缺值", "parameters": {
        "condition": {"op": "not", "args": [{"op": "is_null", "column": "value"}]}}})
    data["steps"][1]["inputs"] = ["known"]
    reviewed = []

    def structured(schema, *_args):
        return intent_response() if schema is DagIntentResponse else ToolWorkflow.model_validate(data)

    def review(_state, candidate, **_extra):
        reviewed.append(candidate)
        return AgentReview(approved=True, reason="一致")

    result = contract_pipeline.prepare({"dataset_id": "dataset", "prompt": "各組平均值"}, structured, review, [])
    assert len(result["attempts"]) == 1
    # The reviewer and the saved plan both see the full form.
    full = {"op": "not", "args": [{"op": "is_null", "args": [{"op": "column", "column": "value"}]}]}
    assert reviewed[0].steps[0].parameters["condition"] == full
    assert result["plan"]["workflow"]["steps"][0]["parameters"]["condition"] == full
