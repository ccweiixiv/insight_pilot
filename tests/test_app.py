import io
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import agent
from backend.app import app
from backend.models import AnalysisIntent, AnalysisRequirement, ChartSpec, FilterSpec
from backend.planning import proposal_issues
from backend.storage import profile_frame, update_run


def wait_status(client: TestClient, run_id: str, expected: str) -> dict:
    for _ in range(100):
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in (expected, "failed"):
            return run
        time.sleep(0.05)
    raise AssertionError("分析逾時")


def test_upload_plan_confirmation_result_and_exports(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    with TestClient(app) as client:
        uploaded = client.post("/api/datasets", files={"file": ("sales.csv", io.BytesIO(
            b"date,category,revenue\n2025-01-01,A,10\n2025-01-20,A,20\n2025-02-02,B,30\n"), "text/csv")})
        assert uploaded.status_code == 200
        dataset_id = uploaded.json()["id"]
        try:
            session = client.post(f"/api/sessions?dataset_id={dataset_id}").json()
            created = client.post("/api/runs", json={"session_id": session["id"], "text": "每月營收"})
            assert created.status_code == 202
            run_id = created.json()["id"]
            planned = wait_status(client, run_id, "awaiting_confirmation")
            assert planned["status"] == "awaiting_confirmation", planned.get("error")
            assert planned["result"] is None
            confirmed = client.post(f"/api/runs/{run_id}/confirm", json={"approved": True})
            assert confirmed.status_code == 202
            complete = wait_status(client, run_id, "completed")
            assert complete["status"] == "completed", complete.get("error")
            chart = complete["result"]["charts"][0]
            assert chart["summary"]["total"] == 60
            assert client.get(f"/api/runs/{run_id}/charts/{chart['id']}.csv").status_code == 200
            assert client.get(f"/api/runs/{run_id}/report.html").status_code == 200
            assert client.get(f"/api/sessions/{session['id']}").json()["runs"][0]["status"] == "completed"
        finally:
            assert client.delete(f"/api/datasets/{dataset_id}").status_code == 200


def test_revision_invalidates_old_plan(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    with TestClient(app) as client:
        uploaded = client.post("/api/datasets", files={"file": ("counts.csv", b"group,value\nA,2\nB,3\n", "text/csv")})
        dataset_id = uploaded.json()["id"]
        try:
            session_id = client.post(f"/api/sessions?dataset_id={dataset_id}").json()["id"]
            run_id = client.post("/api/runs", json={"session_id": session_id, "text": "比較數值"}).json()["id"]
            assert wait_status(client, run_id, "awaiting_confirmation")["status"] == "awaiting_confirmation"
            revised = client.post(f"/api/runs/{run_id}/revise", json={"instructions": "按群組比較"})
            assert revised.status_code == 202
            assert client.post(f"/api/runs/{run_id}/confirm", json={"approved": True}).status_code == 409
            second = wait_status(client, revised.json()["id"], "awaiting_confirmation")
            assert second["status"] == "awaiting_confirmation"
            revised_again = client.post(f"/api/runs/{second['id']}/revise", json={"instructions": "只看數值"})
            third = wait_status(client, revised_again.json()["id"], "awaiting_confirmation")
            assert third["root_prompt"] == "比較數值"
            assert third["revisions"] == ["按群組比較", "只看數值"]
            assert third["display_prompt"] == "修改要求：只看數值"
            assert third["prompt"].count("原始需求：") == 1
            plan = dict(third["plan"])
            plan["clarification"] = "可選補充，不應阻止執行"
            update_run(third["id"], plan=plan)
            confirmed = client.post(f"/api/runs/{third['id']}/confirm", json={"approved": True})
            assert confirmed.status_code == 202
            assert wait_status(client, third["id"], "completed")["status"] == "completed"
        finally:
            client.delete(f"/api/datasets/{dataset_id}")


def test_correlation_request_plans_one_full_matrix(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    with TestClient(app) as client:
        uploaded = client.post("/api/datasets", files={"file": (
            "metrics.csv", b"A,B,C,label\n1,2,4,x\n2,4,3,y\n3,6,2,z\n4,8,1,w\n", "text/csv")})
        dataset_id = uploaded.json()["id"]
        try:
            session_id = client.post(f"/api/sessions?dataset_id={dataset_id}").json()["id"]
            run_id = client.post("/api/runs", json={"session_id": session_id,
                             "text": "交叉比較出欄位之間的正/負相關性"}).json()["id"]
            planned = wait_status(client, run_id, "awaiting_confirmation")
            assert planned["status"] == "awaiting_confirmation", planned.get("error")
            assert len(planned["plan"]["charts"]) == 1
            assert planned["plan"]["charts"][0]["chart_type"] == "heatmap"
            assert planned["plan"]["charts"][0]["x"] is None
            client.post(f"/api/runs/{run_id}/confirm", json={"approved": True})
            complete = wait_status(client, run_id, "completed")
            assert complete["status"] == "completed", complete.get("error")
            chart = complete["result"]["charts"][0]
            assert chart["summary"]["numeric_columns"] == ["A", "B", "C"]
            csv = client.get(f"/api/runs/{run_id}/charts/{chart['id']}.csv")
            assert csv.status_code == 200
            assert "column,A,B,C" in csv.text
        finally:
            client.delete(f"/api/datasets/{dataset_id}")


def test_correlation_request_uses_latest_revision_without_repeating_history() -> None:
    prompt = ("原始需求：比較資料\n修改紀錄（依時間順序，後面的要求優先）：\n"
              "1. 看全部欄位\n2. 改成欄位相關矩陣")
    assert agent._correlation_request(prompt)
    assert agent._latest_request(prompt) == "改成欄位相關矩陣"
    assert not agent._correlation_request(prompt + "\n3. 改成長條圖")
    assert agent._needs_row_filter("只看2025年的 Age、Fare 相關性")


def test_correlation_includes_six_numeric_fields_and_explains_scope(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    frame = pd.DataFrame({"PassengerId": range(1, 31), "Survived": [0, 1, 1] * 10,
                          "Pclass": [3, 1, 2] * 10, "Age": range(20, 50),
                          "SibSp": [0, 1, 2] * 10, "Parch": [0, 0, 1] * 10,
                          "Fare": range(10, 40), "Sex": ["female", "male", "female"] * 10})
    expected = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    with TestClient(app) as client:
        dataset_id = client.post("/api/datasets", files={"file": (
            "passengers.csv", frame.to_csv(index=False).encode(), "text/csv")}).json()["id"]
        try:
            session_id = client.post(f"/api/sessions?dataset_id={dataset_id}").json()["id"]
            run_id = client.post("/api/runs", json={"session_id": session_id,
                                "text": "欄位之間的正/負相關性"}).json()["id"]
            planned = wait_status(client, run_id, "awaiting_confirmation")
            assert planned["status"] == "awaiting_confirmation", planned.get("error")
            assert planned["plan"]["charts"][0]["columns"] == expected
            plan_notes = planned["plan"]["intent"]["data_limitations"]
            assert any("PassengerId" in note and "識別碼" in note for note in plan_notes)
            assert any("Sex" in note and "非數值" in note for note in plan_notes)
            client.post(f"/api/runs/{run_id}/confirm", json={"approved": True})
            complete = wait_status(client, run_id, "completed")
            assert complete["status"] == "completed", complete.get("error")
            chart = complete["result"]["charts"][0]
            assert chart["summary"]["numeric_columns"] == expected
            assert chart["summary"]["pair_count"] == 15
            assert any("Pclass" in note and "編碼" in note for note in complete["result"]["limitations"])
            assert any("PassengerId" in note and "識別碼" in note for note in complete["result"]["limitations"])
            csv = client.get(f"/api/runs/{run_id}/charts/{chart['id']}.csv").text
            assert "column,Survived,Pclass,Age,SibSp,Parch,Fare" in csv
        finally:
            client.delete(f"/api/datasets/{dataset_id}")


def test_correlation_named_columns_and_editable_role(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    with TestClient(app) as client:
        uploaded = client.post("/api/datasets", files={"file": (
            "metrics.csv", b"RecordId,Age,Fare,Extra\n1,20,10,4\n2,30,20,3\n3,40,30,2\n4,50,40,1\n",
            "text/csv")})
        dataset = uploaded.json()
        try:
            assert {c["name"]: c["role"] for c in dataset["columns"]}["RecordId"] == "identifier"
            changed = client.patch(f"/api/datasets/{dataset['id']}/role", json={
                "column": "Extra", "role": "category"})
            assert changed.status_code == 200
            assert {c["name"]: c["role"] for c in changed.json()["columns"]}["Extra"] == "category"
            reloaded = client.get(f"/api/datasets/{dataset['id']}").json()
            assert {c["name"]: c["role"] for c in reloaded["columns"]}["Extra"] == "category"
            session_id = client.post(f"/api/sessions?dataset_id={dataset['id']}").json()["id"]
            run_id = client.post("/api/runs", json={"session_id": session_id,
                             "text": "比較 Age 與 Fare 的相關性"}).json()["id"]
            plan = wait_status(client, run_id, "awaiting_confirmation")["plan"]
            assert plan["charts"][0]["columns"] == ["Age", "Fare"]
            client.post(f"/api/runs/{run_id}/confirm", json={"approved": True})
            result = wait_status(client, run_id, "completed")
            assert result["status"] == "completed", result.get("error")
            assert result["result"]["charts"][0]["summary"]["numeric_columns"] == ["Age", "Fare"]
        finally:
            client.delete(f"/api/datasets/{dataset['id']}")


def test_real_mode_correlation_scope_keeps_row_filter(monkeypatch) -> None:
    frame = pd.DataFrame({"Sex": ["female", "male", "female"],
                          "Age": [20, 30, 40], "Fare": [10, 20, 30]})
    profile = profile_frame(frame, "test", "test", None)

    class FakeModel:
        def with_structured_output(self, *_args, **_kwargs):
            return self

        def invoke(self, *_args, **_kwargs):
            return {"parsed": agent.CorrelationScope(
                columns=["Age", "Fare"],
                filters=[FilterSpec(column="Sex", op="eq", value="female")]),
                "raw": type("Raw", (), {"usage_metadata": {}})(), "parsing_error": None}

    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "_model", lambda: FakeModel())
    plan = agent._correlation_plan("只看女性的 Age、Fare 相關性", profile)
    assert plan.charts[0].columns == ["Age", "Fare"]
    assert plan.charts[0].filters[0].value == "female"
    with pytest.raises(ValueError, match="年份條件"):
        agent._correlation_plan("只看女性且2025年的 Age、Fare 相關性", profile)


def test_correlation_filter_cannot_be_silently_dropped(monkeypatch) -> None:
    profile = profile_frame(pd.DataFrame({"Sex": ["female", "male"],
                                          "Age": [20, 30], "Fare": [10, 20]}), "test", "test", None)

    class FakeModel:
        def with_structured_output(self, *_args, **_kwargs):
            return self

        def invoke(self, *_args, **_kwargs):
            return {"parsed": agent.CorrelationScope(columns=["Age", "Fare"]),
                    "raw": type("Raw", (), {"usage_metadata": {}})(), "parsing_error": None}

    monkeypatch.setattr(agent, "DEMO_MODE", False)
    monkeypatch.setattr(agent, "_model", lambda: FakeModel())
    with pytest.raises(ValueError, match="未辨識資料篩選條件"):
        agent._correlation_plan("只看女性的 Age、Fare 相關性", profile)


def test_demo_plan_uses_both_named_grouping_columns() -> None:
    profile = profile_frame(pd.DataFrame({"月份": ["一月", "一月", "二月"],
                                          "產品": ["A", "B", "A"],
                                          "營收": [10, 20, 30]}), "test", "test", None)
    plan = agent._demo_plan("各月份、各產品的營收堆疊比較", profile)
    spec = plan.charts[0]
    assert (spec.x, spec.series, spec.y) == ("月份", "產品", "營收")
    assert spec.chart_type == "bar"
    assert spec.bar_mode == "stack"
    pivot = agent._demo_plan("月份與產品的營收交叉表", profile)
    assert pivot.charts[0].chart_type == "pivot"
    average = agent._demo_plan("各月份、各產品的平均營收", profile)
    assert average.charts[0].aggregation == "mean"


def test_multi_dimension_plan_rejects_dropped_dimension_or_filter() -> None:
    frame = pd.DataFrame({"月份": ["一月", "二月"], "產品": ["A", "B"], "營收": [10, 20]})
    profile = profile_frame(frame, "test", "test", None)
    intent = AnalysisIntent(goal="比较營收", requirements=[AnalysisRequirement(
        id="q1", question="比較營收", kind="comparison", dimensions=["月份", "產品"],
        measures=["營收"], aggregation="sum", filters=[FilterSpec(column="產品", value="A")])])
    missing_dimension = ChartSpec(requirement_id="q1", title="營收", chart_type="bar", x="月份",
                                  y="營收", aggregation="sum", filters=intent.requirements[0].filters)
    missing_filter = ChartSpec(requirement_id="q1", title="營收", chart_type="bar", x="月份",
                               series="產品", y="營收", aggregation="sum")
    for chart in (missing_dimension, missing_filter):
        issues = proposal_issues(intent, [chart], frame, profile)
        assert issues[0].kind == "intent_mismatch"


def test_demo_correlation_recognizes_explicit_sex_filter(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    profile = profile_frame(pd.DataFrame({"Sex": ["female", "male", "female"],
                                          "Age": [20, 30, 40], "Fare": [10, 20, 30]}),
                            "test", "test", None)
    plan = agent._correlation_plan("只看女性的 Age、Fare 相關性", profile)
    assert plan.charts[0].columns == ["Age", "Fare"]
    assert plan.charts[0].filters == [FilterSpec(column="Sex", op="eq", value="female")]
    with pytest.raises(ValueError, match="年份條件"):
        agent._correlation_plan("只看女性且2025年的 Age、Fare 相關性", profile)


def test_explicit_all_numeric_columns_overrides_default_roles(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    profile = profile_frame(pd.DataFrame({"RecordId": [1, 2, 3],
                                          "Age": [20, 30, 40], "Fare": [10, 20, 30]}),
                            "test", "test", None)
    plan = agent._correlation_plan("全部數值欄位的相關性", profile)
    assert plan.charts[0].columns == ["RecordId", "Age", "Fare"]


def test_correlation_rejects_named_text_columns_instead_of_ignoring_them(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    profile = profile_frame(pd.DataFrame({"Sex": ["female", "male", "female"],
                                          "Embarked": ["S", "C", "Q"],
                                          "Age": [20, 30, 40], "Fare": [10, 20, 30]}),
                            "test", "test", None)
    with pytest.raises(ValueError, match="只接受數值欄位"):
        agent._correlation_plan("Sex 與 Embarked 的相關性", profile)
    with pytest.raises(ValueError, match="不同性別"):
        agent._correlation_plan("同時比較女性與男性的 Age、Fare 相關性", profile)
