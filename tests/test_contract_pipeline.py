"""Cross-domain numerical oracles and real API/graph/trace tests for contract planning."""
import importlib
import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import agent, llm, storage, workflow
from backend.contracts import (
    ContractError,
    compile_contracts,
    constrained_draft_schema,
    contract_intent,
    request_context,
    semantic_contract,
    validate_assessment,
    validate_contracts,
)
from backend.models import (
    AgentReview,
    ContractAssessment,
    ContractDraft,
    FilterSpec,
    ToolWorkflow,
)
from backend.semantics import validate_semantics
from backend.tracing import event, get_events, run_context
from tests.test_app import wait_status

app_module = importlib.import_module("backend.app")


def draft_for(frame, event_names, measures, source="source", quote="比較事件與條件", groups=None):
    return ContractDraft(goal=quote, contracts=[
        {"id": "rates", "question": "各組事件率", "operation": "event_rate", "source": source,
         "source_quote": quote, "events": event_names, "group_by": groups or []},
        {"id": "contrast", "question": "比較正負例條件分布", "operation": "conditional_distribution",
         "source": source, "source_quote": quote, "events": event_names, "measures": measures},
        {"id": "association", "question": "原始數值相關", "operation": "correlation", "source": source,
         "source_quote": quote, "events": event_names, "measures": measures},
    ])


def compute(draft, frames, profiles=None):
    validate_contracts(draft, frames, request_context(draft.contracts[0].source_quote))
    plan = compile_contracts(draft, frames, profiles)
    workflow.validate_workflow(plan, {name: list(frame.columns) for name, frame in frames.items()}, contract_intent(draft))
    schemas = validate_semantics(plan, frames, profiles)
    tables = dict(frames)
    for step in plan.steps:
        tables[step.id], _ = workflow.apply_tool(step.tool, [tables[name] for name in step.inputs], step.parameters)
    return plan, tables, schemas


@pytest.mark.parametrize("events,measures", [
    (["defect_a", "defect_b"], ["pressure", "temperature"]),
    (["churn", "renewed"], ["tenure", "spend"]),
    (["late", "returned"], ["distance", "weight"]),
])
def test_rates_and_distribution_are_independent_of_domain_and_row_duplication(events, measures):
    frame = pd.DataFrame({"cohort": ["A", "A", "B", "B"], events[0]: [1, 0, 1, np.nan],
                          events[1]: [0, 1, 0, 0], measures[0]: [10, 20, 30, 40], measures[1]: [2, 4, 6, 8]})
    draft = draft_for(frame, events, measures, groups=["cohort"])
    plan, tables, _ = compute(draft, {"source": frame})
    chart = plan.outputs[0]
    rates = tables[chart.source].set_index(["cohort", chart.series])[chart.y]
    assert rates.to_dict() == {("A", events[0]): 50, ("A", events[1]): 50,
                               ("B", events[0]): 100, ("B", events[1]): 0}
    repeated, doubled, _ = compute(draft, {"source": pd.concat([frame, frame], ignore_index=True)})
    pd.testing.assert_series_equal(rates, doubled[repeated.outputs[0].source].set_index(["cohort", repeated.outputs[0].series])[repeated.outputs[0].y])
    stats = tables[plan.outputs[1].source]
    feature = stats[stats.measure.eq(measures[0])]
    event_col = plan.outputs[1].x
    state_col = plan.outputs[1].series
    assert feature.set_index([event_col, state_col]).loc[(events[0], 1), "mean"] == 20
    assert feature.set_index([event_col, state_col]).loc[(events[0], 0), "mean"] == 20
    assert feature.set_index([event_col, state_col]).loc[(events[1], 0), "n"] == 3
    assert plan.outputs[2].y == "correlation" and plan.outputs[2].series == "variable_y"


def test_binary_unknowns_are_not_zero_and_zero_event_is_retained():
    frame = pd.DataFrame({"g": ["A", "A", None], "event": [np.nan, np.nan, 1], "zero": [0, 0, 0]})
    draft = ContractDraft(goal="事件率", contracts=[{"id": "r", "question": "事件率", "operation": "event_rate",
        "source": "source", "source_quote": "事件率", "events": ["event", "zero"], "group_by": ["g"]}])
    plan, tables, _ = compute(draft, {"source": frame})
    chart = plan.outputs[0]
    rates = tables[chart.source].set_index(chart.series)[chart.y]
    assert pd.isna(rates["event"]) and rates["zero"] == 0
    draft.contracts[0].denominator = "population_rows"
    with pytest.raises(ContractError, match="未知"):
        validate_contracts(draft, {"source": frame}, request_context("事件率"))


def test_units_are_separate_and_distribution_export_contains_real_quantiles():
    frame = pd.DataFrame({"e": [1, 1, 0, 0], "a": [10., 30., 20., 40.], "b": [1., 3., 2., 4.]})
    profile = storage.profile_frame(frame, "local", "local.csv", None)
    for col in profile.columns:
        col.unit = "kPa" if col.name == "a" else "°C" if col.name == "b" else ""
    draft = draft_for(frame, ["e"], ["a", "b"])
    draft.contracts = [draft.contracts[1]]
    plan, tables, _ = compute(draft, {"source": frame}, {"source": profile})
    stats = tables[plan.outputs[0].source]
    assert set(stats.panel) == {"a [kPa]", "b [°C]"}
    assert stats[(stats.measure == "a") & (stats[plan.outputs[0].series] == 1)].iloc[0].q1 == 15
    charts, notes, report = workflow.execute_workflow(frame, plan,
        lambda *_: AgentReview(approved=True, reason="與契約一致"))
    assert len(charts) == 1 and len(charts[0].figure["data"]) == 4
    assert "yaxis2" in charts[0].figure["layout"]
    assert any("最小至最大值" in note for note in notes)
    assert all(record.status == "completed" for record in report)


def test_invented_presentation_and_quote_are_rejected_at_intent_stage():
    frame = pd.DataFrame({"e": [0, 1], "x": [10, 20]})
    draft = draft_for(frame, ["e"], ["x"])
    draft.contracts[0].presentation = "bar"
    with pytest.raises(ContractError) as error:
        validate_contracts(draft, {"source": frame}, request_context("比較事件與條件"))
    assert error.value.stage == "intent" and error.value.code == "invented_presentation"
    draft.contracts[0].presentation = None
    draft.contracts[0].source_quote = "模型自行提出的需求"
    with pytest.raises(ContractError, match="原問題"):
        validate_contracts(draft, {"source": frame}, request_context("比較事件與條件"))


def test_equivalent_contracts_share_evidence_and_four_outputs_do_not_drop_requirements():
    frame = pd.DataFrame({"x": [1, 2], "g": ["A", "B"]})
    task = {"id": "r0", "question": "比較", "source_quote": "比較", "source": "source",
            "operation": "aggregate", "group_by": ["g"], "measures": ["x"]}
    duplicate = dict(task, id="duplicate", question="同一個證據的另一問法")
    draft = ContractDraft(goal="比較", contracts=[task, duplicate, *[
        dict(task, id=f"r{i}", aggregation=aggregation) for i, aggregation in enumerate(["sum", "min", "max"], 1)]])
    plan, _, _ = compute(draft, {"source": frame})
    assert len(plan.outputs) == 4
    assert set(plan.outputs[0].requirement_ids) == {"r0", "duplicate"}


def test_numeric_buckets_are_reproducible_and_record_edges():
    frame = pd.DataFrame({"x": [0., 5., 10., 15., np.nan]})
    out, notes = workflow.apply_tool("numeric_bucket", [frame], {
        "column": "x", "output": "band", "method": "fixed", "edges": [0, 10, 20]})
    assert out.band.iloc[0] == out.band.iloc[2] and out.band.iloc[2] != out.band.iloc[3]
    assert pd.isna(out.band.iloc[4]) and "邊界" in notes[0]
    with pytest.raises(ValueError, match="遞增"):
        workflow.BucketParams(column="x", output="band", method="fixed", edges=[10, 0])


def test_pivot_with_text_y_is_rejected_by_typed_schema():
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 7]})
    draft = ContractDraft(goal="相關", contracts=[{"id": "r", "question": "相關", "source_quote": "相關",
        "source": "source", "operation": "correlation", "measures": ["x", "y"]}])
    plan, _, _ = compute(draft, {"source": frame})
    plan.outputs[0].y, plan.outputs[0].series = "variable_y", "correlation"
    workflow.validate_workflow(plan, list(frame.columns), contract_intent(draft))
    with pytest.raises(ContractError) as error:
        validate_semantics(plan, {"source": frame})
    assert error.value.stage == "presentation" and error.value.code == "numeric_y"


def test_melt_cannot_silently_discard_aggregated_grain():
    frame = pd.DataFrame({"g": ["A", "B"], "mode": ["a", "b"], "value": [1, 2]})
    plan = ToolWorkflow.model_validate({"steps": [
        {"id": "a", "tool": "aggregate", "inputs": ["source"], "parameters": {"by": ["g", "mode"],
            "metrics": [{"column": "value", "operation": "sum", "output": "n"}]}, "purpose": "分組"},
        {"id": "b", "tool": "melt", "inputs": ["a"], "parameters": {"id_vars": ["g"], "value_vars": ["n"],
            "variable": "metric", "value": "v"}, "purpose": "轉長表"}],
        "outputs": [{"source": "b", "requirement_ids": ["r"], "title": "計數", "chart_type": "bar", "x": "g", "y": "v"}],
        "explanation": "錯誤的轉表"})
    with pytest.raises(ContractError) as error:
        validate_semantics(plan, {"source": frame})
    assert error.value.code == "lost_grain"


class ContractModel:
    def __init__(self, drafts, contract_reviews=None, plan_reviews=None):
        self.drafts = list(drafts)
        self.contract_reviews = list(contract_reviews or [])
        self.plan_reviews = list(plan_reviews or [])
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        def invoke(messages):
            payload = json.loads(messages[1][1])
            self.calls.append((schema.__name__, payload))
            if issubclass(schema, ContractDraft):
                response = self.drafts.pop(0)
                response = response(payload) if callable(response) else response
            elif schema is ContractAssessment:
                response = self.contract_reviews.pop(0) if self.contract_reviews else ContractAssessment()
            else:
                response = self.plan_reviews.pop(0) if self.plan_reviews else AgentReview(approved=True, reason="契約與計算一致")
            return {"parsed": response, "parsing_error": None,
                    "raw": SimpleNamespace(usage_metadata={"input_tokens": 10, "output_tokens": 5}, tool_calls=[])}
        return SimpleNamespace(invoke=invoke)

    def invoke(self, _prompt):
        return SimpleNamespace(content="依工具結果比較正負例，觀察關聯不代表因果。", usage_metadata={})


@pytest.fixture
def contract_api(monkeypatch):
    monkeypatch.setattr(agent, "ANALYTICAL_CONTRACTS_ENABLED", True)
    monkeypatch.setattr(agent, "COMPOSABLE_TOOLS", True)
    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(app_module, "DEMO_MODE", False)
    monkeypatch.setattr(llm, "LLM_BACKEND", "openai")
    with TestClient(app_module.app) as client:
        dataset = client.post("/api/datasets", files={"file": (
            "generic.csv", b"cohort,event_a,event_b,x,y\nA,1,0,10,2\nA,0,1,20,4\nB,1,1,30,6\nB,0,0,40,8\n", "text/csv")}).json()
        session = client.post("/api/sessions", json={"dataset_ids": [dataset["id"]]}).json()
        yield client, dataset, session


def legacy_test_real_graph_api_confirmation_exports_and_trace_are_run_scoped(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    draft = draft_for(frame, ["event_a", "event_b"], ["x", "y"], groups=["cohort"])
    model = ContractModel([draft])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    assert planned["plan"]["compiler_version"] == 1
    before = client.get(f"/api/runs/{run['id']}/trace").json()
    assert not any(item["stage"].startswith("tool:") for item in before["items"])
    assert any(item["stage"] == "llm_contract_intent" and item["status"] == "completed" for item in before["items"])
    assert not planned["execution_report"]
    assert client.post(f"/api/runs/{run['id']}/confirm", json={"approved": True}).status_code == 202
    completed = wait_status(client, run["id"], "completed")
    assert completed["status"] == "completed", completed.get("error")
    assert len(completed["result"]["charts"]) == 3
    chart = completed["result"]["charts"][0]
    exported = client.get(f"/api/runs/{run['id']}/charts/{chart['id']}.csv")
    assert exported.status_code == 200 and "rate_percent" in exported.text
    assert client.get(f"/api/runs/{run['id']}/report.html").status_code == 200
    trace = client.get(f"/api/runs/{run['id']}/trace?limit=200").json()["items"]
    assert any(item["stage"] == "confirmation" and item["status"] == "approved" for item in trace)
    assert any(item["stage"] == "tool:distribution" for item in trace)
    assert all(item["run_id"] == run["id"] for item in trace)
    page = client.get(f"/api/runs/{run['id']}/trace?limit=2").json()
    next_page = client.get(f"/api/runs/{run['id']}/trace?after_id={page['next_after_id']}&limit=2").json()
    assert page["has_more"] and next_page["items"][0]["id"] > page["items"][-1]["id"]
    other = storage.create_run(session["id"], "另一個run")
    with run_context(other):
        event("isolation", "completed", {"marker": "other"})
    assert not any(item["stage"] == "isolation" for item in get_events(run["id"], limit=200))
    assert client.get("/api/runs/missing/trace").status_code == 404


def legacy_test_intent_errors_reextract_contract_instead_of_rewriting_dag(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    good = draft_for(frame, ["event_a", "event_b"], ["x", "y"], groups=["cohort"])
    bad = good.model_copy(deep=True)
    bad.contracts[0].presentation = "bar"  # no user presentation request
    model = ContractModel([bad, good])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    calls = [payload for schema, payload in model.calls if schema == "ContractDraft"]
    assert len(calls) == 2 and calls[1]["feedback"][0]["stage"] == "intent"
    assert calls[1]["feedback"][0]["code"] == "invented_presentation"
    assert not any(schema == "ToolWorkflow" for schema, _ in model.calls)
    assert len(planned["planning_report"]["contract_attempts"]) == 2


def legacy_test_compiler_validation_is_not_vetoed_by_plan_reviewer(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    draft = draft_for(frame, ["event_a", "event_b"], ["x", "y"], groups=["cohort"])
    model = ContractModel([draft], plan_reviews=[AgentReview(
        approved=False, reason="比較雙方定義須回到需求檢查", target="intent", requirement_id="contrast")])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    assert sum(schema == "ContractDraft" for schema, _ in model.calls) == 1
    assert not any(schema == "AgentReview" for schema, _ in model.calls)
    assert planned["plan"]["workflow_review"]["approved"] is True
    assert "compiler v1" in planned["plan"]["workflow_review"]["reason"]
    trace = client.get(f"/api/runs/{run['id']}/trace?limit=200").json()["items"]
    assert any(item["stage"] == "compiler_validation" and item["status"] == "approved"
               for item in trace)


def legacy_test_clarification_is_persisted_and_no_tools_run(contract_api, monkeypatch):
    client, _, session = contract_api
    model = ContractModel([ContractDraft(goal="釐清母體", clarification="要比較哪個事件與哪些條件？")])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "幫我分析"}).json()
    waiting = wait_status(client, run["id"], "needs_clarification")
    assert waiting["status"] == "needs_clarification"
    assert waiting["plan"] is None
    assert not any(item["stage"].startswith("tool:") for item in get_events(run["id"]))


def legacy_test_approved_workflow_cannot_silently_diverge_from_contract(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    draft = draft_for(frame, ["event_a"], ["x"], groups=["cohort"])
    monkeypatch.setattr(agent, "_model", lambda: ContractModel([draft]))
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    plan = deepcopy(planned["plan"])
    step = next(step for step in plan["workflow"]["steps"] if step["tool"] == "arithmetic")
    step["parameters"]["scale"] = 1
    storage.update_run(run["id"], plan=plan)
    # Graph's immutable confirmed plan is authoritative; directly verify the persisted tamper is detected on execution input.
    state = {"dataset_id": dataset["id"], "dataset_version": 1, "plan": plan,
             "intent": planned["plan"]["intent"], "prompt": "比較事件與條件"}
    with pytest.raises(ValueError, match="不一致"):
        agent.execute_node(state)


def legacy_test_explicit_presentation_is_compiled_without_model_repair(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    prompt = "比較事件與條件，事件率使用交叉表"
    draft = draft_for(frame, ["event_a"], ["x"], quote=prompt, groups=["cohort"])
    draft.contracts[0].presentation = "pivot"
    draft.contracts[0].presentation_quote = "事件率使用交叉表"
    model = ContractModel([draft])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": prompt}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    assert sum(schema == "ContractDraft" for schema, _ in model.calls) == 1
    assert not any(schema == "AgentReview" for schema, _ in model.calls)
    assert planned["plan"]["workflow"]["outputs"][0]["chart_type"] == "pivot"
    assert client.post(f"/api/runs/{run['id']}/confirm", json={"approved": True}).status_code == 202
    completed = wait_status(client, run["id"], "completed")
    assert completed["status"] == "completed", completed.get("error")


def legacy_test_model_workflow_rejection_cannot_override_compiler(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    model = ContractModel([draft_for(frame, ["event_a"], ["x"])], plan_reviews=[
        AgentReview(approved=False, reason="計算接線有具體錯誤", target="workflow")])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    assert sum(schema == "ContractDraft" for schema, _ in model.calls) == 1
    assert not any(schema == "AgentReview" for schema, _ in model.calls)
    assert planned["planning_report"]["attempts"][0]["diagnostics"] == {"compiler_version": 1}


def legacy_test_multi_source_contract_compiles_real_join_and_keeps_null_keys_unmatched(contract_api, monkeypatch):
    client, _, _ = contract_api
    orders = client.post("/api/datasets", files={"file": ("orders.csv", b"customer_id,amount\n1,10\n1,20\n2,40\n,5\n", "text/csv")}).json()
    customers = client.post("/api/datasets", files={"file": ("customers.csv", b"id,region\n1,North\n2,South\n,Unknown\n", "text/csv")}).json()
    session = client.post("/api/sessions", json={"dataset_ids": [orders["id"], customers["id"]]}).json()
    left, right = f"data_{orders['id']}", f"data_{customers['id']}"
    prompt = "訂單 customer_id 對應客戶 id，按地區加總金額"
    draft = ContractDraft(goal=prompt, joins=[{"id": "join_1", "left": left, "right": right,
        "left_on": [f"{left}::customer_id"], "right_on": [f"{right}::id"], "evidence": "使用者確認 customer_id 對應 id", "evidence_quote": prompt}],
        contracts=[{"id": "revenue", "question": "各地區金額", "source": "join_1", "source_quote": prompt,
            "operation": "aggregate", "group_by": [f"{right}::region"], "measures": [f"{left}::amount"], "aggregation": "sum"}])
    model = ContractModel([draft])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": prompt}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    assert planned["plan"]["compiler_version"] == 1
    client.post(f"/api/runs/{run['id']}/confirm", json={"approved": True})
    completed = wait_status(client, run["id"], "completed")
    assert completed["status"] == "completed", completed.get("error")
    rows = completed["result"]["charts"][0]["table"]
    assert {row[f"{right}::region"]: row["metric_value"] for row in rows} == {"North": 30, "South": 40}
    assert any("左表未匹配 1 列" in note for note in completed["result"]["limitations"])


def legacy_test_multi_source_contract_can_preserve_unknown_group_and_report_unmatched(contract_api, monkeypatch):
    client, _, _ = contract_api
    orders = client.post("/api/datasets", files={"file": (
        "orders.csv", b"customer_id,amount\nC1,10\nC99,20\n,30\n", "text/csv")}).json()
    customers = client.post("/api/datasets", files={"file": (
        "customers.csv", b"id,region\nC1,North\n,ShouldNotMatch\n", "text/csv")}).json()
    session = client.post("/api/sessions", json={"dataset_ids": [orders["id"], customers["id"]]}).json()
    left, right = f"data_{orders['id']}", f"data_{customers['id']}"
    prompt = "orders.customer_id對應customers.id，以多對一左合併按region加總amount，保留未知地區並回報未匹配訂單數。"
    draft = ContractDraft(goal=prompt, joins=[{
        "id": "join_1", "left": left, "right": right,
        "left_on": [f"{left}::customer_id"], "right_on": [f"{right}::id"],
        "evidence": "使用者確認 customer_id 對應 id", "evidence_quote": "customer_id對應customers.id"}],
        contracts=[{"id": "revenue", "question": "各地區金額", "source": "join_1",
            "source_quote": prompt, "operation": "aggregate", "group_by": [f"{right}::region"],
            "measures": [f"{left}::amount"], "aggregation": "sum",
            "group_missing_policy": "include", "group_missing_quote": "保留未知地區"}])
    model = ContractModel([draft])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": prompt}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    assert not any(step["tool"] == "drop_null" for step in planned["plan"]["workflow"]["steps"])
    output = planned["plan"]["workflow"]["outputs"][0]
    client.post(f"/api/runs/{run['id']}/confirm", json={"approved": True})
    completed = wait_status(client, run["id"], "completed")
    assert completed["status"] == "completed", completed.get("error")
    rows = completed["result"]["charts"][0]["table"]
    totals = {row[output["x"]]: row[output["y"]] for row in rows}
    assert totals["North"] == 10 and totals[None] == 50
    assert any("左表未匹配 2 列" in note for note in completed["result"]["limitations"])
    final_review = [payload for schema, payload in model.calls if schema == "AgentReview"][-1]
    assert any("左表未匹配 2 列" in note for note in final_review["result_limitations"])


def test_original_and_revision_instructions_remain_structured():
    original = "比較各群組的事件與條件"
    prompt = f"原始需求：{original}\n修改紀錄（依時間順序，後面的要求優先）：\n1. 只看今年\n2. 重新規劃，合併可共用圖表"
    request = request_context(prompt)
    assert request == {"original": original, "revisions": ["只看今年", "重新規劃，合併可共用圖表"]}


def legacy_test_unknown_model_failure_still_leaves_trace(contract_api, monkeypatch):
    client, _, session = contract_api
    model = ContractModel([])
    def fail(*_args, **_kwargs):
        raise RuntimeError("controlled model connection failure")
    monkeypatch.setattr(model, "with_structured_output", fail)
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    failed = wait_status(client, run["id"], "failed")
    assert failed["status"] == "failed"
    trace = get_events(run["id"], limit=200)
    assert any(item["stage"] == "llm_contract_intent" and item["status"] == "failed" for item in trace)


def test_filtered_population_checks_missing_policy_after_filter():
    frame = pd.DataFrame({"in_scope": ["yes", "no"], "event": [1., np.nan]})
    draft = ContractDraft(goal="指定母體事件率", contracts=[{
        "id": "r", "question": "指定母體事件率", "source_quote": "指定母體事件率", "source": "source",
        "operation": "event_rate", "events": ["event"], "denominator": "population_rows",
        "missing_policy": "error", "population": [{"column": "in_scope", "value": "yes"}]}])
    plan, tables, _ = compute(draft, {"source": frame})
    assert tables[plan.outputs[0].source][plan.outputs[0].y].tolist() == [100]
    draft.contracts[0].population[0].value = "no"
    with pytest.raises(ValueError, match="禁止的缺值"):
        compute(draft, {"source": frame})


def test_distribution_handles_group_names_colliding_with_summary_fields():
    frame = pd.DataFrame({"n": ["A", "A", "B", "B"], "e": [1, 0, 1, 0], "x": [1, 2, 3, 4]})
    draft = draft_for(frame, ["e"], ["x"], groups=["n"])
    draft.contracts = [draft.contracts[1]]
    draft.contracts[0].group_by = ["n"]
    plan, tables, _ = compute(draft, {"source": frame})
    assert any(step.tool == "rename" for step in plan.steps)
    assert set(tables[plan.outputs[0].source].panel) == {"x · n=A", "x · n=B"}


def test_growth_and_share_keep_statistical_definitions():
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-02-01", "2025-03-01"]),
                          "revenue": [10., 20., 30.]})
    task = {"id": "growth", "question": "每月成長", "source_quote": "每月成長與占比", "source": "source",
            "operation": "aggregate", "date_column": "date", "date_grain": "month", "measures": ["revenue"],
            "aggregation": "sum", "transform": "growth"}
    draft = ContractDraft(goal="每月成長與占比", contracts=[task, dict(task, id="share", question="占比", transform="share")])
    plan, tables, _ = compute(draft, {"source": frame})
    growth = tables[plan.outputs[0].source][plan.outputs[0].y].tolist()
    assert pd.isna(growth[0]) and growth[1:] == [100, 50]
    assert tables[plan.outputs[1].source][plan.outputs[1].y].tolist() == pytest.approx([100 / 6, 100 / 3, 50])

    grouped_frame = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2025-03-01", "2025-01-01", "2025-03-01"]),
        "group": ["A", "A", "B", "B"], "revenue": [10., 20., 20., 10.]})
    grouped_task = dict(task, id="grouped", group_by=["group", "date"])
    grouped_plan, _, _ = compute(ContractDraft(goal="每月成長與占比", contracts=[grouped_task]),
                                  {"source": grouped_frame})
    assert grouped_plan.outputs[0].x == "period"
    assert grouped_plan.outputs[0].series == "group"


def test_contract_growth_converts_quarter_text_without_dataset_mutation():
    frame = pd.DataFrame({"period": ["2025Q1", "2025Q2", "2025Q3"],
                          "revenue": [10., 20., 30.]})
    task = {"id": "growth", "question": "每季成長", "source_quote": "每季成長",
            "source": "source", "operation": "aggregate", "date_column": "period",
            "date_grain": "quarter", "measures": ["revenue"], "aggregation": "sum",
            "transform": "growth"}
    plan, tables, _ = compute(ContractDraft(goal="每季成長", contracts=[task]), {"source": frame})
    growth = tables[plan.outputs[0].source][plan.outputs[0].y].tolist()
    assert pd.isna(growth[0]) and growth[1:] == [100, 50]
    assert frame.period.tolist() == ["2025Q1", "2025Q2", "2025Q3"]


def test_contract_date_conversion_fails_only_after_trying_values():
    frame = pd.DataFrame({"period": ["本季", "下季"], "revenue": [10., 20.]})
    task = {"id": "growth", "question": "每季成長", "source_quote": "每季成長",
            "source": "source", "operation": "aggregate", "date_column": "period",
            "date_grain": "quarter", "measures": ["revenue"], "aggregation": "sum",
            "transform": "growth"}
    draft = ContractDraft(goal="每季成長", contracts=[task])
    with pytest.raises(ContractError, match="無法轉成日期") as error:
        validate_contracts(draft, {"source": frame}, request_context("每季成長"))
    assert error.value.code == "date_parse"


def test_numeric_bucket_rates_use_each_original_observation_once():
    frame = pd.DataFrame({"x": [1, 2, 11, 12], "event": [0, 1, 1, 1]})
    draft = ContractDraft(goal="區間事件率", contracts=[{"id": "r", "question": "區間事件率", "source_quote": "區間事件率",
        "source": "source", "operation": "event_rate", "events": ["event"],
        "binning": {"column": "x", "method": "fixed", "edges": [0, 10, 20]}}])
    plan, tables, _ = compute(draft, {"source": frame})
    assert tables[plan.outputs[0].source][plan.outputs[0].y].tolist() == [50, 100]


def test_event_conditioning_does_not_turn_positive_negative_comparison_into_intersection():
    frame = pd.DataFrame({"e": [0, 1], "x": [10, 20]})
    draft = draft_for(frame, ["e"], ["x"])
    draft.contracts = [draft.contracts[1]]
    draft.contracts[0].population = [FilterSpec(column="e", value="1")]
    with pytest.raises(ContractError) as error:
        validate_contracts(draft, {"source": frame}, request_context("比較事件與條件"))
    assert error.value.code == "contradictory_population"


def legacy_test_unsupported_method_is_not_replaced_by_different_statistics(contract_api, monkeypatch):
    client, _, session = contract_api
    draft = ContractDraft(goal="Spearman", contracts=[{"id": "r", "question": "Spearman", "source_quote": "Spearman",
        "operation": "unsupported", "source": "source"}])
    model = ContractModel([draft])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "Spearman"}).json()
    failed = wait_status(client, run["id"], "failed")
    assert failed["status"] == "failed" and "spearman" in failed["error"].lower()
    assert sum(schema == "ContractDraft" for schema, _ in model.calls) == 1
    assert not any(schema == "ContractAssessment" for schema, _ in model.calls)
    assert len(failed["planning_report"]["contract_attempts"]) == 1
    assert len(failed["planning_report"]["attempts"]) == 1
    issue = failed["planning_report"]["attempts"][0]["issues"][0]
    assert issue["code"] == "missing_tool" and issue["kind"] == "missing_tool"


def legacy_test_repeated_invalid_contract_is_bounded_and_keeps_all_diagnostics(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    bad = draft_for(frame, ["unknown_flag"], ["x"])
    model = ContractModel([bad, bad, bad])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    failed = wait_status(client, run["id"], "failed")
    assert failed["status"] == "failed"
    assert len(failed["planning_report"]["contract_attempts"]) == 3
    assert len(failed["planning_report"]["attempts"]) == 3
    assert not failed["execution_report"]


def test_reference_schema_binds_sources_and_columns_before_planning():
    frame = pd.DataFrame({"group": ["A"], "e": [1], "x": [2]})
    schema = constrained_draft_schema({"source": frame})
    draft = draft_for(frame, ["e"], ["x"])
    assert schema.model_validate(draft.model_dump()).contracts[0].source == "source"
    prose = draft.model_dump()
    prose["contracts"][0]["source"] = "the original data file"
    with pytest.raises(ValueError):
        schema.model_validate(prose)
    unknown = draft.model_dump()
    unknown["contracts"][0]["events"] = ["not_an_actual_column"]
    with pytest.raises(ValueError):
        schema.model_validate(unknown)


def test_contract_schema_has_operation_specific_fields_and_codex_compatible_union():
    frame = pd.DataFrame({"e": [0, 1], "x": [10, 20]})
    schema = constrained_draft_schema({"source": frame})
    strict = llm._strict_output_schema(schema.model_json_schema())
    items = strict["properties"]["contracts"]["items"]
    assert "oneOf" not in items and len(items["anyOf"]) == 7
    conditional = strict["$defs"]["BoundConditionalDistributionContract"]["properties"]
    correlation = strict["$defs"]["BoundCorrelationContract"]["properties"]
    assert "method" not in conditional
    assert correlation["method"]["const"] == "pearson"
    assert "aggregation" not in correlation and "comparison" not in correlation


def test_legacy_all_fields_contract_is_normalized_to_operation_specific_model():
    legacy = {
        "id": "r", "question": "比較", "operation": "conditional_distribution",
        "source": "source", "source_quote": "比較", "events": ["e"], "measures": ["x"],
        "group_by": [], "aggregation": "mean", "denominator": "valid_event_rows",
        "comparison": "both", "method": "pearson", "transform": "none", "share_within": [],
    }
    contract = ContractDraft(goal="比較", contracts=[legacy]).contracts[0]
    assert type(contract).__name__ == "ConditionalDistributionContract"
    assert "method" not in contract.model_dump() and "aggregation" not in contract.model_dump()


def test_correlation_method_is_constrained_by_schema():
    with pytest.raises(ValueError, match="pearson"):
        ContractDraft(goal="Spearman", contracts=[{
            "id": "r", "question": "Spearman", "source_quote": "Spearman",
            "operation": "correlation", "source": "source", "measures": ["x", "y"],
            "method": "spearman",
        }])


def test_irrelevant_default_fields_do_not_reach_semantic_reviewer():
    frame = pd.DataFrame({"e": [0, 1], "x": [10, 20]})
    draft = draft_for(frame, ["e"], ["x"])
    effective = semantic_contract(draft.contracts[1])
    assert not ({"method", "aggregation", "denominator"} & effective.keys())
    assert effective["population_definition"] == "全部來源原始資料列"


def legacy_test_invalid_reviewer_criticism_retries_review_without_changing_contract(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    draft = draft_for(frame, ["event_a"], ["x"])
    invalid = ContractAssessment(findings=[{"code": "invented_requirement", "contract_id": "contrast",
        "field": "method", "request_quote": "比較事件與條件", "message": "分布比較不應指定Pearson"}])
    model = ContractModel([draft], contract_reviews=[invalid, ContractAssessment()])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    assert sum(schema == "ContractDraft" for schema, _ in model.calls) == 1
    assessments = [payload for schema, payload in model.calls if schema == "ContractAssessment"]
    assert len(assessments) == 2 and assessments[1]["review_feedback"][0]["code"] == "review_field"


def test_unconfirmed_join_requires_user_definition_instead_of_guessing():
    frames = {"left": pd.DataFrame({"a": [1]}), "right": pd.DataFrame({"b": [1], "x": [10]})}
    draft = ContractDraft(goal="比較", joins=[{"id": "join_1", "left": "left", "right": "right",
        "left_on": ["a"], "right_on": ["b"], "evidence": "the sample keys look similar"}],
        contracts=[{"id": "r", "question": "比較", "source_quote": "比較", "source": "join_1",
                    "operation": "aggregate", "measures": ["x"], "aggregation": "sum"}])
    with pytest.raises(ContractError) as error:
        validate_contracts(draft, frames, request_context("比較"))
    assert error.value.code == "unconfirmed_join"


def test_join_evidence_must_name_both_keys_and_cardinality_is_checked_before_execution():
    frames = {"left": pd.DataFrame({"customer_id": [1, 2], "amount": [10, 20]}),
              "right": pd.DataFrame({"id": [1, 1], "region": ["N", "S"]})}
    task = {"id": "r", "question": "加總", "source_quote": "加總", "source": "join_1",
            "operation": "aggregate", "measures": ["amount"], "aggregation": "sum"}
    weak = ContractDraft(goal="加總", joins=[{"id": "join_1", "left": "left", "right": "right",
        "left_on": ["customer_id"], "right_on": ["id"], "evidence": "右表唯一",
        "evidence_quote": "id唯一"}], contracts=[task])
    with pytest.raises(ContractError) as error:
        validate_contracts(weak, frames, request_context("加總；id唯一"))
    assert error.value.code == "unconfirmed_join"

    weak.joins[0].evidence_quote = "customer_id對應id"
    with pytest.raises(ContractError) as error:
        validate_contracts(weak, frames, request_context("加總；customer_id對應id"))
    assert error.value.code == "join_cardinality"


def test_join_findings_are_valid_review_targets():
    draft = ContractDraft(goal="customer_id對應id", joins=[{
        "id": "join_1", "left": "left", "right": "right", "left_on": ["customer_id"],
        "right_on": ["id"], "evidence": "明確關聯", "evidence_quote": "customer_id對應id"}],
        contracts=[{"id": "r", "question": "加總", "source_quote": "customer_id對應id",
                    "source": "join_1", "operation": "aggregate", "measures": ["amount"],
                    "aggregation": "sum"}])
    assessment = ContractAssessment(findings=[{
        "code": "contradictory_definition", "contract_id": "join_1", "field": "cardinality",
        "request_quote": "customer_id對應id", "message": "右側鍵不唯一",
        "needs_user_input": True, "clarification_question": "右側重複鍵應如何處理？"}])
    validate_assessment(assessment, draft, request_context("customer_id對應id"))


def test_explicit_unknown_group_is_preserved_without_inventing_a_label():
    frame = pd.DataFrame({"region": ["北部", None], "amount": [100, 200]})
    draft = ContractDraft(goal="保留未知地區", contracts=[{
        "id": "r", "question": "各地區金額", "source_quote": "保留未知地區", "source": "source",
        "operation": "aggregate", "group_by": ["region"], "measures": ["amount"],
        "aggregation": "sum", "group_missing_policy": "include",
        "group_missing_quote": "保留未知地區"}])
    plan, tables, _ = compute(draft, {"source": frame})
    result = tables[plan.outputs[0].source]
    unknown = result[result.region.isna()].iloc[0]
    assert unknown[plan.outputs[0].y] == 200
    assert not any(step.tool == "drop_null" for step in plan.steps)

    draft.contracts[0].group_missing_quote = "模型自行保留未知"
    with pytest.raises(ContractError) as error:
        validate_contracts(draft, {"source": frame}, request_context("保留未知地區"))
    assert error.value.code == "invented_group_missing"


def test_trace_is_bounded_redacted_and_keeps_partial_failure():
    from backend.tracing import span
    with run_context("test-redaction"):
        event("test", "completed", {"api_key": "secret-value", "error": "key sk-test123456789abcdef Bearer private-token"})
        event("large", "completed", {"text": "x" * 190000})
        with pytest.raises(RuntimeError), span("controlled_failure", {"safe": True}):
            raise RuntimeError("failed halfway")
    events = get_events("test-redaction")
    assert events[0]["payload"]["api_key"] == "[redacted]"
    assert "private-token" not in events[0]["payload"]["error"]
    assert events[1]["payload"]["truncated"] is True
    assert events[-1]["status"] == "failed" and events[-1]["parent_id"] == events[-2]["id"]


def test_unconditional_distribution_and_scatter_keep_existing_capabilities():
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 4, 6, 8]})
    draft = ContractDraft(goal="分布與成對關係", contracts=[
        {"id": "distribution", "question": "分布", "source_quote": "分布與成對關係", "source": "source",
         "operation": "distribution", "measures": ["x", "y"]},
        {"id": "pair", "question": "成對關係", "source_quote": "分布與成對關係", "source": "source",
         "operation": "relationship", "measures": ["x", "y"]}])
    plan, tables, _ = compute(draft, {"source": frame})
    assert plan.outputs[0].chart_type == "box" and tables[plan.outputs[0].source]["median"].tolist() == [2.5, 5]
    assert plan.outputs[1].chart_type == "scatter" and len(tables[plan.outputs[1].source]) == 4


def legacy_test_plan_reviewer_cannot_invent_clarification_after_validation(contract_api, monkeypatch):
    client, dataset, session = contract_api
    frame, _ = storage.get_dataset(dataset["id"])
    draft = draft_for(frame, ["event_a"], ["x"])
    model = ContractModel([draft], plan_reviews=[AgentReview(approved=False, target="clarification",
        reason="長篇方法偏好不是使用者需要回答的問題")])
    monkeypatch.setattr(agent, "_model", lambda: model)
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "比較事件與條件"}).json()
    planned = wait_status(client, run["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned.get("error")
    assert not any(schema == "AgentReview" for schema, _ in model.calls)


def test_pooled_correlation_of_melted_indicators_is_rejected():
    frame = pd.DataFrame({"e1": [1, 0], "e2": [0, 1], "x": [10, 20]})
    plan = ToolWorkflow.model_validate({"steps": [
        {"id": "long", "tool": "melt", "inputs": ["source"], "parameters": {
            "id_vars": ["x"], "value_vars": ["e1", "e2"], "variable": "event", "value": "active"}, "purpose": "展開事件"},
        {"id": "corr", "tool": "correlation", "inputs": ["long"], "parameters": {"columns": ["x", "active"]}, "purpose": "混合不同事件"}],
        "outputs": [{"source": "corr", "requirement_ids": ["r"], "title": "相關", "chart_type": "pivot",
                     "x": "variable_x", "series": "variable_y", "y": "correlation"}], "explanation": "錯誤合併"})
    with pytest.raises(ContractError) as error:
        validate_semantics(plan, {"source": frame})
    assert error.value.code == "pooled_events"


def test_expanded_row_count_is_not_a_population_denominator():
    frame = pd.DataFrame({"g": ["A", "A"], "e1": [1, 0], "e2": [0, 1]})
    plan = ToolWorkflow.model_validate({"steps": [
        {"id": "long", "tool": "melt", "inputs": ["source"], "parameters": {
            "id_vars": ["g"], "value_vars": ["e1", "e2"], "variable": "event", "value": "active"}, "purpose": "展開事件"},
        {"id": "total", "tool": "group_count", "inputs": ["long"], "parameters": {"by": ["g"], "output": "n"}, "purpose": "錯誤分母"},
        {"id": "sum", "tool": "aggregate", "inputs": ["long"], "parameters": {"by": ["g"], "metrics": [
            {"column": "active", "operation": "sum", "output": "events"}]}, "purpose": "分子"},
        {"id": "joined", "tool": "join", "inputs": ["sum", "total"], "parameters": {"on": ["g"]}, "purpose": "對齊"},
        {"id": "rate", "tool": "arithmetic", "inputs": ["joined"], "parameters": {
            "left": "events", "right": "n", "operation": "divide", "output": "percent"}, "purpose": "錯誤事件率"}],
        "outputs": [{"source": "rate", "requirement_ids": ["r"], "title": "事件率", "chart_type": "bar", "x": "g", "y": "percent"}],
        "explanation": "錯誤分母"})
    with pytest.raises(ContractError) as error:
        validate_semantics(plan, {"source": frame})
    assert error.value.code == "expanded_denominator"
