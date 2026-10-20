"""Persistent run-scoped events; no credentials or private model reasoning are recorded."""
import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from backend.storage import connect

_run = ContextVar("agent_run", default=None)
_parent = ContextVar("agent_span", default=None)
MAX_PAYLOAD = 180_000


def _redact(value):
    if isinstance(value, dict):
        return {key: "[redacted]" if str(key).lower() in {
            "api_key", "authorization", "password", "secret", "access_token", "refresh_token"
        } else _redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r"sk-[A-Za-z0-9_-]{10,}", "[redacted]", value)
        return re.sub(r"(?i)Bearer\s+\S+", "Bearer [redacted]", value)
    return value


def _payload(value):
    encoded = json.dumps(_redact(value), ensure_ascii=False, default=str)
    if len(encoded) > MAX_PAYLOAD:
        return json.dumps({"truncated": True, "original_characters": len(encoded),
                           "preview": encoded[:MAX_PAYLOAD]}, ensure_ascii=False)
    return encoded


def event(stage, status, payload=None, *, elapsed_ms=None, run_id=None):
    run_id = run_id or _run.get()
    if not run_id:
        return None
    with connect() as conn:
        cursor = conn.execute("""INSERT INTO agent_events
            (run_id,parent_id,stage,status,created_at,elapsed_ms,payload) VALUES (?,?,?,?,?,?,?)""",
            (run_id, _parent.get(), stage, status, datetime.now(UTC).isoformat(), elapsed_ms,
             _payload(payload or {})))
        return cursor.lastrowid


@contextmanager
def run_context(run_id):
    token = _run.set(run_id)
    try:
        yield
    finally:
        _run.reset(token)


@contextmanager
def span(stage, request=None):
    started = time.perf_counter()
    parent = event(stage, "started", {"input": request or {}})
    token = _parent.set(parent)
    output = {}
    try:
        yield output
    except Exception as exc:
        event(stage, "failed", {"error_type": type(exc).__name__, "error": str(exc), **output},
              elapsed_ms=round((time.perf_counter() - started) * 1000))
        raise
    else:
        event(stage, "completed", {"output": output},
              elapsed_ms=round((time.perf_counter() - started) * 1000))
    finally:
        _parent.reset(token)


def get_events(run_id, after_id=0, limit=100):
    with connect() as conn:
        rows = conn.execute("""SELECT * FROM agent_events WHERE run_id=? AND id>?
            ORDER BY id LIMIT ?""", (run_id, after_id, limit)).fetchall()
    return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]
