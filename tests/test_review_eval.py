from collections import Counter

import pytest

from backend import agent
from backend.models import AgentReview
from scripts import run_review_evals
from scripts.run_review_evals import Workspace, _apply, load_cases, report, review, summarize

CASES = load_cases()
METADATA = {"backend": "test", "model": "fake", "git_sha": "abc", "git_dirty": False, "repeat": 1}


def reviewed(monkeypatch, cases, decide):
    monkeypatch.setattr(agent, "_review_workflow", lambda state, workflow, **extra: AgentReview(
        approved=decide(state, workflow, extra), reason="測試"))
    workspace = Workspace(cases)
    return [review(workspace, case, 1) for case in cases]


def test_every_label_matches_what_the_plan_delivers():
    workspace = Workspace(CASES)
    found = {case["id"]: workspace.check_label(case) for case in CASES}
    assert {key: value[0] for key, value in found.items()} == {case["id"]: case["label"] for case in CASES}, found


def test_suite_covers_both_directions():
    assert Counter((case["label"], case["group"]) for case in CASES) == {
        ("sound", "once_blocked"): 16, ("sound", "accepted"): 10,
        ("broken", "recorded"): 6, ("broken", "mutated"): 10}
    assert all(case["evidence"] in run_review_evals.EVIDENCE
               for case in CASES if case["group"] == "once_blocked")


def test_a_mutated_plan_differs_from_its_base_and_leaves_the_base_alone():
    by_id = {case["id"]: case for case in CASES}
    for case in CASES:
        if "base" in case:
            base = by_id[case["base"]]
            assert base["label"] == "sound"
            assert case["intent"] == base["intent"]
            assert case["workflow"] != base["workflow"]


def test_edit_must_hit_an_existing_place():
    with pytest.raises(ValueError, match="不存在"):
        _apply({"steps": [{"id": "a", "parameters": {}}]}, {"path": "steps.a.parameters.typo", "value": 1})


@pytest.mark.parametrize("approves,wrong", [(True, ("miss", 16)), (False, ("false_block", 26))])
def test_a_reviewer_with_one_answer_fails_one_side(monkeypatch, approves, wrong):
    summary = summarize(reviewed(monkeypatch, CASES, lambda *_: approves))
    name, count = wrong
    other = "false_block" if name == "miss" else "miss"
    assert (summary[name]["wrong"], summary[name]["cases_ever_wrong"]) == (count, count)
    assert summary[other]["wrong"] == 0


def test_reviewer_gets_what_the_product_sends(monkeypatch):
    seen = {}

    def decide(state, workflow, extra):
        seen.update(state=state, workflow=workflow, extra=extra)
        return True

    case = next(case for case in CASES if case["id"] == "region_totals")
    reviewed(monkeypatch, [case], decide)
    assert seen["extra"]["stage"] == "before_confirmation" and seen["extra"]["table_schemas"]
    assert {source["name"] for source in seen["state"]["sources"]} == {"shipments.csv", "stores.csv"}
    text = str(seen["workflow"].model_dump()) + str(seen["state"]["intent"])
    assert "{{" not in text
    # The label and the note about the defect must never reach the model.
    assert not {"label", "defect", "worry", "group", "origin"} & set(seen["state"])


def test_provider_errors_are_left_out_and_agent_errors_count_as_blocking(monkeypatch):
    case = next(case for case in CASES if case["id"] == "recent_average")
    workspace = Workspace([case])
    results = []
    for error in (ConnectionError("斷線"), agent.InvalidProposal("格式錯誤")):
        def fail(*_args, _error=error, **_kwargs):
            raise _error
        monkeypatch.setattr(agent, "_review_workflow", fail)
        results.append(review(workspace, case, 1))
    summary = summarize(results)
    assert summary["environment_errors"] == 1
    assert (summary["false_block"]["trials"], summary["false_block"]["wrong"]) == (1, 1)
    text = report(METADATA, [case], results)
    assert "格式錯誤" in text and "斷線" not in text
