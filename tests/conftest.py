"""Keep API regression fixtures out of the developer's data library."""
import importlib
import sqlite3

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from backend import agent, analysis, metrics, storage, workflow


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    # Existing fixtures exercise the persisted/legacy planner. Contract pipeline has its own corpus.
    monkeypatch.setattr(agent, "ANALYTICAL_CONTRACTS_ENABLED", False)
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "app.sqlite3")
    monkeypatch.setattr(metrics, "METRICS_DB", tmp_path / "metrics.sqlite3")
    metrics.initialize()
    for module in (storage, analysis, workflow, importlib.import_module("backend.app")):
        monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    storage.initialize()
    with sqlite3.connect(":memory:", check_same_thread=False) as connection:
        monkeypatch.setattr(agent.graph, "checkpointer", SqliteSaver(connection))
        yield
