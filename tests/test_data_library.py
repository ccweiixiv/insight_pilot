import importlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import agent, storage, tracing, workflow
from backend.models import DatasetMetadata
from backend.sources import load_sources
from tests.multi_fixture import ExplanationModel, structured_call
from tests.test_app import wait_status

api_module = importlib.import_module("backend.app")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "app.sqlite3")
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(workflow, "DATA_DIR", tmp_path)
    monkeypatch.setattr(api_module, "DATA_DIR", tmp_path)
    storage.initialize()
    with TestClient(api_module.app) as client:
        yield client


def upload(client, name="orders.csv", data=b"customer_id,amount\n1,10\n1,20\n2,40\n"):
    response = client.post("/api/datasets", files={"file": (name, data, "text/csv")})
    assert response.status_code == 200, response.text
    return response.json()


def sources(client):
    a = upload(client)
    b = upload(client, "customers.csv", b"id,region\n1,North\n2,South\n")
    return a, b


def enable_multi(monkeypatch):
    for module in (api_module, agent):
        monkeypatch.setattr(module, "DEMO_MODE", False)
        monkeypatch.setattr(module, "COMPOSABLE_TOOLS", True)
    monkeypatch.setattr(agent, "_structured_call", structured_call)
    monkeypatch.setattr(agent, "_model", ExplanationModel)


def test_metadata_persists_through_type_role_and_conflict(client):
    data = upload(client)
    saved = client.patch(f"/api/datasets/{data['id']}/metadata", json={
        "version": 1, "description": "每列一筆訂單", "columns": [
            {"name": "amount", "description": "含稅金額", "unit": "TWD", "codes": "0 表示免費"}]}).json()
    assert saved["version"] == 2
    typed = client.patch(f"/api/datasets/{data['id']}/type", json={"column": "amount", "dtype": "text"})
    assert typed.status_code == 200
    client.patch(f"/api/datasets/{data['id']}/role", json={"column": "amount", "role": "category"})
    restored = client.get(f"/api/datasets/{data['id']}").json()
    assert restored["version"] == 4
    assert restored["description"] == "每列一筆訂單"
    assert restored["columns"][1]["unit"] == "TWD"
    assert restored["columns"][1]["codes"] == "0 表示免費"
    assert client.patch(f"/api/datasets/{data['id']}/metadata", json={"version": 1}).status_code == 409
    assert client.patch(f"/api/datasets/{data['id']}/metadata", json={
        "version": 4, "columns": [{"name": "missing"}]}).status_code == 400
    assert client.get(f"/api/datasets/{data['id']}").json()["version"] == 4


def test_suggestion_gate_draft_and_failure(client, monkeypatch):
    data = upload(client)
    path = f"/api/datasets/{data['id']}/metadata/suggestions"
    monkeypatch.setattr(api_module, "COLUMN_AI_SUGGESTIONS_ENABLED", False)
    assert client.post(path).status_code == 409
    monkeypatch.setattr(api_module, "COLUMN_AI_SUGGESTIONS_ENABLED", True)
    monkeypatch.setattr(api_module, "DEMO_MODE", False)
    monkeypatch.setattr(api_module, "LLM_CONFIGURED", True)

    def suggest(schema, instruction, payload, metric):
        assert "preview" not in payload
        assert len(payload["columns"][0]["sample"]) <= 3
        return DatasetMetadata(description="AI 草稿", columns=[{"name": "amount", "unit": "TWD"}])

    monkeypatch.setattr(api_module, "_structured_call", suggest)
    assert client.get("/api/health").json()["column_ai_suggestions"]
    assert client.post(path).json()["description"] == "AI 草稿"
    assert client.get(f"/api/datasets/{data['id']}").json()["description"] == ""
    monkeypatch.setattr(api_module, "_structured_call", lambda *args: (_ for _ in ()).throw(RuntimeError("offline")))
    assert client.post(path).status_code == 502
    assert client.patch(f"/api/datasets/{data['id']}/metadata", json={"version": 1, "description": "手動"}).status_code == 200


def test_empty_multiple_sessions_and_archive_preserve_history(client):
    a, b = sources(client)
    session = client.post("/api/sessions", json={"dataset_ids": []}).json()
    assert session["datasets"] == []
    assert client.post("/api/runs", json={"session_id": session["id"], "text": "分析"}).status_code == 400
    second = client.post(f"/api/sessions?dataset_id={a['id']}").json()
    result = client.patch(f"/api/sessions/{session['id']}/datasets", json={"dataset_ids": [a["id"], b["id"]]})
    assert result.status_code == 200
    run_id = storage.create_run(session["id"], "分析")
    assert client.patch(f"/api/sessions/{session['id']}/datasets", json={"dataset_ids": []}).status_code == 409
    assert client.delete(f"/api/datasets/{b['id']}").status_code == 409
    storage.update_run(run_id, status="awaiting_confirmation")
    assert client.delete(f"/api/datasets/{b['id']}").status_code == 409
    storage.update_run(run_id, status="cancelled")
    assert client.delete(f"/api/datasets/{b['id']}").status_code == 200
    assert len(client.get("/api/datasets").json()) == 1
    assert len(client.get(f"/api/sessions/{session['id']}").json()["runs"]) == 1
    assert len(client.get("/api/sessions").json()) == 2
    assert client.get(f"/api/sessions/{second['id']}").json()["runs"] == []
    assert client.post("/api/runs", json={"session_id": session["id"], "text": "分析"}).status_code == 409
    assert client.patch(f"/api/sessions/{session['id']}/datasets", json={"dataset_ids": [a["id"]]}).status_code == 200
    storage.initialize()
    assert storage.get_session(session["id"])["dataset_ids"] == [a["id"]]
    assert len(storage.get_run(run_id)["sources"]) == 2


def test_delete_session_removes_history_but_preserves_shared_dataset(client, monkeypatch):
    dataset = upload(client)
    deleted = client.post(f"/api/sessions?dataset_id={dataset['id']}").json()
    retained = client.post(f"/api/sessions?dataset_id={dataset['id']}").json()
    run_id = storage.create_run(deleted["id"], "分析")
    storage.update_run(run_id, status="completed", result={"answer": "完成"})
    tracing.event("test", "completed", run_id=run_id)
    checkpoint_deletions = []
    monkeypatch.setattr(api_module, "delete_run_checkpoints", checkpoint_deletions.extend)

    response = client.delete(f"/api/sessions/{deleted['id']}")

    assert response.status_code == 200
    assert response.json() == {"deleted": True}
    assert checkpoint_deletions == [run_id]
    assert client.get(f"/api/sessions/{deleted['id']}").status_code == 404
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert tracing.get_events(run_id) == []
    assert [item["id"] for item in client.get("/api/sessions").json()] == [retained["id"]]
    assert client.get(f"/api/sessions/{retained['id']}").status_code == 200
    assert client.get(f"/api/datasets/{dataset['id']}").status_code == 200


def test_delete_session_rejects_active_analysis(client, monkeypatch):
    dataset = upload(client)
    session = client.post(f"/api/sessions?dataset_id={dataset['id']}").json()
    run_id = storage.create_run(session["id"], "分析")
    checkpoint_deletions = []
    monkeypatch.setattr(api_module, "delete_run_checkpoints", checkpoint_deletions.extend)

    response = client.delete(f"/api/sessions/{session['id']}")

    assert response.status_code == 409
    assert storage.get_run(run_id)["status"] == "planning"
    assert storage.get_session(session["id"])["id"] == session["id"]
    assert checkpoint_deletions == []


def test_source_changes_and_run_creation_are_serialized(client):
    a, b = sources(client)
    session = storage.create_session([a["id"]])
    barrier = Barrier(2)

    def change():
        barrier.wait()
        try:
            storage.change_session_sources(session, [b["id"]])
            return True
        except storage.ConflictError:
            return False

    def create():
        barrier.wait()
        return storage.create_run(session, "分析")

    with ThreadPoolExecutor(max_workers=2) as pool:
        changed, created = pool.submit(change), pool.submit(create)
        changed, run_id = changed.result(), created.result()
    expected = b["id"] if changed else a["id"]
    assert storage.get_run(run_id)["sources"][0]["id"] == expected
    assert storage.get_session(session)["dataset_ids"] == [expected]


def test_multi_analysis_actual_totals_revision_exports_and_archive(client, monkeypatch):
    enable_multi(monkeypatch)
    a, b = sources(client)
    session = client.post("/api/sessions", json={"dataset_ids": [a["id"], b["id"]]}).json()
    run = client.post("/api/runs", json={"session_id": session["id"], "text": "關聯不明，按地區分析"}).json()
    question = wait_status(client, run["id"], "needs_clarification")
    assert question["status"] == "needs_clarification"
    assert "customer_id" in question["error"]
    assert client.post(f"/api/runs/{run['id']}/confirm", json={"approved": True}).status_code == 409
    revised = client.post(f"/api/runs/{run['id']}/revise", json={"instructions": "customer_id 對應 id"}).json()
    planned = wait_status(client, revised["id"], "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation", planned["error"]
    assert planned["plan"]["dataset_versions"] == {a["id"]: 1, b["id"]: 1}
    assert planned["result"] is None
    assert planned["revisions"] == ["customer_id 對應 id"]
    client.post(f"/api/runs/{revised['id']}/confirm", json={"approved": True})
    complete = wait_status(client, revised["id"], "completed")
    assert complete["status"] == "completed", complete["error"]
    chart = complete["result"]["charts"][0]
    region = f"data_{b['id']}::region"
    assert {r[region]: r["revenue"] for r in chart["table"]} == {"North": 30, "South": 40}
    assert chart["summary"]["source_row_counts"] == {f"data_{a['id']}": 3, f"data_{b['id']}": 2}
    assert len(complete["execution_report"]) == 3
    assert client.delete(f"/api/datasets/{a['id']}").status_code == 200
    assert "orders.csv" in client.get(f"/api/runs/{revised['id']}/report.html").text
    assert client.get(f"/api/runs/{revised['id']}/charts/{chart['id']}.csv").status_code == 200


def test_secondary_source_metadata_invalidates_pending_plan(client, monkeypatch):
    enable_multi(monkeypatch)
    a, b = sources(client)
    sid = storage.create_session([a["id"], b["id"]])
    rid = client.post("/api/runs", json={"session_id": sid, "text": "按地區分析"}).json()["id"]
    planned = wait_status(client, rid, "awaiting_confirmation")
    assert planned["status"] == "awaiting_confirmation"
    client.patch(f"/api/datasets/{b['id']}/metadata", json={"version": 1, "description": "已更新定義"})
    client.post(f"/api/runs/{rid}/confirm", json={"approved": True})
    failed = wait_status(client, rid, "failed")
    assert "已變更" in failed["error"]
    assert not failed["result"]
    assert failed["sources"][1]["description"] == ""


def test_multi_mode_gate_and_source_load_version(client, monkeypatch):
    a, b = sources(client)
    sid = storage.create_session([a["id"], b["id"]])
    monkeypatch.setattr(api_module, "DEMO_MODE", True)
    result = client.post("/api/runs", json={"session_id": sid, "text": "分析"})
    assert result.status_code == 400
    assert storage.get_session(sid)["runs"] == []
    snapshots = storage.get_session(sid)["datasets"]
    frames, _, summaries = load_sources(snapshots)
    assert set(frames) == {s["source"] for s in snapshots}
    assert summaries[snapshots[0]["source"]]["name"] == "orders.csv"


def test_legacy_database_migration_is_idempotent(tmp_path, monkeypatch):
    path = tmp_path / "old.sqlite3"
    frame = pd.DataFrame({"amount": [1]})
    profile = storage.profile_frame(frame, "old", "old.csv", None)
    with sqlite3.connect(path) as conn:
        conn.executescript('''CREATE TABLE datasets (id TEXT PRIMARY KEY, name TEXT, sheet TEXT, path TEXT, profile TEXT);
            CREATE TABLE sessions (id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE runs (id TEXT PRIMARY KEY, session_id TEXT, prompt TEXT, status TEXT, plan TEXT, result TEXT,
                               error TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);''')
        conn.execute("INSERT INTO datasets VALUES ('old', 'old.csv', NULL, 'unused', ?)", (profile.model_dump_json(),))
        conn.execute("INSERT INTO sessions (id, dataset_id) VALUES ('chat', 'old')")
        conn.execute("INSERT INTO runs (id, session_id, prompt, status) VALUES ('run', 'chat', '比較', 'completed')")
    monkeypatch.setattr(storage, "DB_PATH", path)
    storage.initialize()
    storage.initialize()
    session = storage.get_session("chat")
    assert session["dataset_ids"] == ["old"]
    assert storage.list_sessions()[0]["title"] == "比較"
    assert session["runs"][0]["sources"][0]["id"] == "old"
    storage.change_session_sources("chat", [])
    storage.initialize()
    assert storage.get_session("chat")["dataset_ids"] == []
    with storage.connect() as conn:
        assert json.loads(conn.execute("SELECT sources FROM runs").fetchone()[0])[0]["id"] == "old"


def test_start_run_uses_transaction_snapshot_even_with_stale_request_dataset(client, monkeypatch):
    a, b = sources(client)
    sid = storage.create_session([b["id"]])
    rid = storage.create_run(sid, "分析")
    monkeypatch.setattr(agent.graph, "invoke", lambda state, config: state)
    state = agent.start_run(rid, sid, a["id"], "分析")
    assert state["dataset_id"] == b["id"]
    assert state["sources"][0]["id"] == b["id"]


def test_legacy_profile_roles_inferred_when_loading_captured_source(client):
    data = upload(client)
    with storage.connect() as conn:
        row = conn.execute("SELECT profile FROM datasets WHERE id=?", (data["id"],)).fetchone()
        profile = json.loads(row[0])
        for col in profile["columns"]:
            col.pop("role")
        conn.execute("UPDATE datasets SET profile=? WHERE id=?", (json.dumps(profile), data["id"]))
    sid = storage.create_session(data["id"])
    snapshots = storage.get_session(sid)["datasets"]
    _, profiles, _ = load_sources(snapshots)
    assert [c.role for c in profiles[snapshots[0]["source"]].columns] == ["identifier", "measure"]
