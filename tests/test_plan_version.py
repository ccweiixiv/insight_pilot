import io
import time

from fastapi.testclient import TestClient

from backend import agent
from backend.app import app


def test_type_change_invalidates_pending_plan(monkeypatch) -> None:
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    with TestClient(app) as client:
        uploaded = client.post("/api/datasets", files={"file": ("metric.csv", io.BytesIO(b"group,value\nA,1\nB,2\n"), "text/csv")})
        dataset_id = uploaded.json()["id"]
        try:
            session_id = client.post(f"/api/sessions?dataset_id={dataset_id}").json()["id"]
            run_id = client.post("/api/runs", json={"session_id": session_id, "text": "比較"}).json()["id"]
            for _ in range(100):
                current = client.get(f"/api/runs/{run_id}").json()
                if current["status"] == "awaiting_confirmation":
                    break
                time.sleep(0.05)
            assert current["status"] == "awaiting_confirmation"
            changed = client.patch(f"/api/datasets/{dataset_id}/type", json={"column": "value", "dtype": "text"})
            assert changed.status_code == 200
            assert changed.json()["version"] == 2
            client.post(f"/api/runs/{run_id}/confirm", json={"approved": True})
            for _ in range(100):
                current = client.get(f"/api/runs/{run_id}").json()
                if current["status"] == "failed":
                    break
                time.sleep(0.05)
            assert current["status"] == "failed"
            assert "欄位型別已變更" in current["error"]
        finally:
            client.delete(f"/api/datasets/{dataset_id}")
