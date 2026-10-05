import io
import time

from fastapi.testclient import TestClient

from backend import agent
from backend.app import app
from backend.storage import update_run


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
