"""A question asked after others gets what they settled; a first question is sent exactly as before."""
import uuid

import pytest
from test_dag_pipeline_v2 import _configured_v2_graph, intent_response, workflow

from backend import agent
from backend.models import AgentReview, DagIntentResponse, ToolWorkflow


def run(prompt, status="completed", plan=True):
    intent = intent_response().intent.model_dump()
    intent["requirements"][0]["population"] = "city 為「高雄」的課程"
    return {"prompt": prompt, "status": status, "plan": {"intent": intent} if plan else None,
            "result": {"answer": "共 6 堂。"} if status == "completed" else None, "sources": []}


def test_history_says_which_rows_each_answer_covered(monkeypatch):
    runs = [run("第一題"), run("沒有計畫", plan=False), *[run("被取代", "superseded")] * 4, run("目前", "planning")]
    monkeypatch.setattr(agent, "get_session", lambda _id: {"runs": runs})
    first, second = agent._history("s")
    assert first["question"] == "第一題" and first["answer"] == "共 6 堂。"
    assert first["settled"][0]["population"] == "city 為「高雄」的課程"
    assert set(first["settled"][0]) <= set(agent.SETTLED)
    assert second["settled"] == []


@pytest.mark.parametrize("history", [[], [{"question": "高雄有幾堂課？", "answer": "6 堂", "settled": []}]])
def test_both_reviews_see_the_chat_only_when_there_is_one(monkeypatch, history):
    _configured_v2_graph(monkeypatch)
    monkeypatch.setattr(agent, "_history", lambda _id: history)
    sent = []

    def structured(schema, _instruction, payload, _metric):
        sent.append((schema, payload))
        return {DagIntentResponse: intent_response, ToolWorkflow: workflow,
                AgentReview: lambda: AgentReview(approved=True, reason="符合")}[schema]()

    monkeypatch.setattr(agent, "_structured_call", structured)
    run_id = uuid.uuid4().hex
    try:
        agent.start_run(run_id, "session", "dataset", "各組平均是多少？")
        agent.resume_run(run_id, True)
    finally:
        agent.graph.checkpointer.delete_thread(run_id)
    reviews = [payload for schema, payload in sent if schema is AgentReview]
    assert [payload["stage"] for payload in reviews] == ["before_confirmation", "after_workflow"]
    # A first question must not change at all, or every suite would need a new run.
    assert all(payload.get("history", []) == history and ("history" in payload) is bool(history) for payload in reviews)
    for schema in (DagIntentResponse, ToolWorkflow):
        request = next(payload for sent_schema, payload in sent if sent_schema is schema)["request"]
        assert request == {**({"earlier_in_this_chat": history} if history else {}),
                           "original": "各組平均是多少？", "revisions": []}
