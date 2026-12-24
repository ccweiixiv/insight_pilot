import pandas as pd
import pytest

from backend import contract_pipeline
from backend.join_keys import ambiguous_join_keys
from backend.models import AgentReview, DagIntentResponse, ToolWorkflow
from backend.planning import data_summary
from backend.semantics import validate_semantics
from backend.storage import profile_frame

INV, MEM = "data_inv", "data_mem"


def _sources(invoices, members, *, roles=None, descriptions=None):
    """Frames and profiles shaped like load_sources returns them for a multi-source run."""
    frames, profiles = {}, {}
    for source, name, frame in ((INV, "invoices.csv", invoices), (MEM, "members.csv", members)):
        profile = profile_frame(frame, source, name, None)
        for column in profile.columns:
            column.role = (roles or {}).get(column.name, column.role)
            column.description = (descriptions or {}).get(column.name, "")
            column.name = f"{source}::{column.name}"
        frames[source] = frame.rename(columns=lambda c, s=source: f"{s}::{c}")
        profiles[source] = profile
    return frames, profiles


def _members():
    return pd.DataFrame({"member_id": ["A101", "A102", "A103", "A104"],
                         "referral_code": ["A103", "A101", "A104", "A102"],
                         "tier": ["金卡", "銀卡", "銀卡", "一般"]})


def _invoices():
    return pd.DataFrame({"buyer_code": ["A101", "A102", "A103", "A104", "A101"],
                         "amount": [1200, 800, 500, 300, 700]})


def _workflow(left=f"{INV}::buyer_code", right=f"{MEM}::member_id"):
    return ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "joined", "tool": "join", "inputs": [INV, MEM], "purpose": "join",
             "parameters": {"left_on": [left], "right_on": [right], "how": "inner", "cardinality": "many_to_one"}},
            {"id": "totals", "tool": "aggregate", "inputs": ["joined"], "purpose": "sum",
             "parameters": {"by": [f"{MEM}::tier"],
                            "metrics": [{"column": f"{INV}::amount", "operation": "sum", "output": "total"}]}}],
        "outputs": [{"source": "totals", "requirement_ids": ["q1"], "title": "各等級金額",
                     "chart_type": "bar", "x": f"{MEM}::tier", "y": "total"}],
        "explanation": "join then sum",
    })


def _ask(frames, profiles, original="比較各會員等級的發票金額合計。", revisions=(), workflow=None):
    request = {"original": original, "revisions": list(revisions)}
    workflow = workflow or _workflow()
    return ambiguous_join_keys(workflow, frames, profiles, request, validate_semantics(workflow, frames, profiles))


def test_two_equally_matching_keys_without_a_statement_ask_the_user():
    questions = _ask(*_sources(_invoices(), _members()))
    assert len(questions) == 1
    assert questions[0]["options"] == ["member_id", "referral_code"]
    assert "buyer_code" in questions[0]["question"]
    assert "referral_code" not in questions[0]["question"]


def test_a_request_naming_the_pair_settles_it():
    assert _ask(*_sources(_invoices(), _members()), original="buyer_code 對應 member_id，比較各等級發票金額。") == []


def test_the_saved_clarification_answer_settles_it_only_for_the_chosen_column():
    answer = "問題 1：invoices.csv 的 buyer_code 應對應 members.csv 的哪個欄位？\n回答：member_id"
    frames, profiles = _sources(_invoices(), _members())
    assert _ask(frames, profiles, revisions=[answer]) == []
    # The planner ignoring the answer and joining on the other column is asked again.
    other = _workflow(right=f"{MEM}::referral_code")
    assert _ask(frames, profiles, revisions=[answer], workflow=other)


def test_a_column_description_naming_the_pair_settles_it():
    frames, profiles = _sources(_invoices(), _members(), descriptions={"buyer_code": "買方，對應會員 member_id"})
    assert _ask(frames, profiles) == []


def test_names_in_separate_statements_do_not_count_as_a_stated_pair():
    frames, profiles = _sources(_invoices(), _members(), descriptions={"buyer_code": "買方代碼"})
    assert _ask(frames, profiles, original="member_id 是會員編號。比較各等級發票金額。")


def test_a_single_matching_column_does_not_ask():
    members = _members().assign(referral_code=["R1", "R2", "R3", "R4"])
    assert _ask(*_sources(_invoices(), members)) == []


def test_measure_and_non_unique_columns_are_not_candidate_keys():
    members = _members().assign(referral_code=["A101", "A101", "A102", "A102"])  # not unique
    assert _ask(*_sources(_invoices(), members)) == []
    frames, profiles = _sources(_invoices(), _members(), roles={"referral_code": "measure"})
    assert _ask(frames, profiles) == []


def test_an_ambiguous_key_on_the_left_side_is_found_too():
    invoices = _invoices().assign(seller_code=["A101", "A102", "A103", "A104", "A102"])
    questions = _ask(*_sources(invoices, _members().drop(columns="referral_code")))
    assert questions and questions[0]["options"] == ["buyer_code", "seller_code"]


def _prepared(side, tool, parameters, key):
    """The usual plan, with one step between a source and the join."""
    data = _workflow().model_dump()
    data["steps"].insert(0, {"id": "ready", "tool": tool, "inputs": [side], "parameters": parameters, "purpose": "p"})
    join = data["steps"][1]
    position = 0 if side == INV else 1
    join["inputs"][position] = "ready"
    join["parameters"]["left_on" if side == INV else "right_on"] = [key]
    return ToolWorkflow.model_validate(data)


@pytest.mark.parametrize("workflow", [
    _prepared(MEM, "project", {"columns": [f"{MEM}::member_id", f"{MEM}::tier"],
                               "rename": {f"{MEM}::member_id": "member"}}, "member"),
    _prepared(INV, "cast", {"casts": [{"column": f"{INV}::buyer_code", "dtype": "string", "output": "buyer"}]}, "buyer"),
    _prepared(INV, "filter", {"condition": {"op": "gt", "args": [
        {"op": "column", "column": f"{INV}::amount"}, {"op": "literal", "value": 0}]}}, f"{INV}::buyer_code"),
    _prepared(INV, "derive", {"columns": {f"{INV}::buyer_code": {"op": "coalesce", "args": [
        {"op": "column", "column": f"{INV}::buyer_code"}, {"op": "literal", "value": "無"}]}}}, f"{INV}::buyer_code"),
])
def test_a_key_prepared_before_the_join_is_still_checked(workflow):
    questions = _ask(*_sources(_invoices(), _members()), workflow=workflow)
    assert [item["options"] for item in questions] == [["member_id", "referral_code"]]
    assert _ask(*_sources(_invoices(), _members()), original="buyer_code 對應 member_id。", workflow=workflow) == []


def test_joining_two_branches_of_one_table_does_not_ask():
    workflow = ToolWorkflow.model_validate({
        "workflow_version": 2, "explanation": "share",
        "steps": [
            {"id": "totals", "tool": "aggregate", "inputs": [MEM], "purpose": "p", "parameters": {
                "by": [f"{MEM}::member_id"], "metrics": [{"operation": "row_count", "output": "n"}]}},
            {"id": "named", "tool": "project", "inputs": ["totals"], "purpose": "p", "parameters": {
                "columns": [f"{MEM}::member_id", "n"], "rename": {f"{MEM}::member_id": "member"}}},
            {"id": "joined", "tool": "join", "inputs": [MEM, "named"], "purpose": "p", "parameters": {
                "left_on": [f"{MEM}::member_id"], "right_on": ["member"], "how": "left",
                "cardinality": "one_to_one"}}],
        "outputs": [{"source": "joined", "requirement_ids": ["q1"], "title": "t", "chart_type": "table", "x": "n"}]})
    assert _ask(*_sources(_invoices(), _members()), workflow=workflow) == []


def test_prepare_asks_before_the_plan_review(monkeypatch):
    frames, profiles = _sources(_invoices(), _members())
    summaries = {source: data_summary(frames[source], profiles[source]) for source in frames}
    monkeypatch.setattr(contract_pipeline, "load_sources", lambda _s: (frames, profiles, summaries))

    def structured(schema, _instruction, _payload, _metric):
        if schema is DagIntentResponse:
            return DagIntentResponse.model_validate({"intent": {
                "goal": "各等級金額", "requirements": [{
                    "id": "q1", "question": "各會員等級的發票金額合計", "sources": [INV, MEM],
                    "required_columns": [f"{INV}::buyer_code", f"{INV}::amount", f"{MEM}::tier"],
                    "calculation": "依會員等級加總金額"}]}})
        assert schema is ToolWorkflow
        return _workflow()

    def review(*_args, **_kwargs):
        raise AssertionError("an ambiguous key must be asked before the plan review")

    state = {"prompt": "比較各會員等級的發票金額合計。",
             "sources": [{"id": "i", "source": INV, "version": 1}, {"id": "m", "source": MEM, "version": 1}]}
    result = contract_pipeline.prepare(state, structured, review, [])
    assert "plan" not in result
    assert result["clarification_questions"][0]["options"] == ["member_id", "referral_code"]
    assert result["attempts"][-1]["diagnostics"]["ambiguous_join_keys"]


def test_prepare_still_reaches_confirmation_when_the_key_is_unambiguous(monkeypatch):
    frames, profiles = _sources(_invoices(), _members().assign(referral_code=["R1", "R2", "R3", "R4"]))
    summaries = {source: data_summary(frames[source], profiles[source]) for source in frames}
    monkeypatch.setattr(contract_pipeline, "load_sources", lambda _s: (frames, profiles, summaries))

    def structured(schema, *_args):
        if schema is DagIntentResponse:
            return DagIntentResponse.model_validate({"intent": {
                "goal": "各等級金額", "requirements": [{
                    "id": "q1", "question": "各會員等級的發票金額合計", "sources": [INV, MEM],
                    "required_columns": [f"{INV}::buyer_code", f"{INV}::amount", f"{MEM}::tier"],
                    "calculation": "依會員等級加總金額"}]}})
        return _workflow()

    state = {"prompt": "比較各會員等級的發票金額合計。",
             "sources": [{"id": "i", "source": INV, "version": 1}, {"id": "m", "source": MEM, "version": 1}]}
    result = contract_pipeline.prepare(state, structured, lambda *_a, **_k: AgentReview(approved=True, reason="ok"), [])
    assert result["plan"]["workflow"]["workflow_version"] == 2
