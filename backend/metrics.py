import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from backend.config import DATA_DIR

METRICS_DB = DATA_DIR / "metrics.sqlite3"


def initialize() -> None:
    with sqlite3.connect(METRICS_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS calls (
            id INTEGER PRIMARY KEY, stage TEXT NOT NULL, elapsed_ms INTEGER NOT NULL,
            input_tokens INTEGER, output_tokens INTEGER, fallback INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")


def record(stage: str, elapsed_ms: int, input_tokens: int | None = None,
           output_tokens: int | None = None, fallback: bool = False) -> None:
    with sqlite3.connect(METRICS_DB) as conn:
        conn.execute("INSERT INTO calls (stage, elapsed_ms, input_tokens, output_tokens, fallback) VALUES (?, ?, ?, ?, ?)",
                     (stage, elapsed_ms, input_tokens, output_tokens, int(fallback)))


@contextmanager
def timer(stage: str) -> Iterator[dict[str, Any]]:
    started = time.perf_counter()
    usage: dict[str, Any] = {}
    try:
        yield usage
    finally:
        record(stage, round((time.perf_counter() - started) * 1000),
               usage.get("input_tokens"), usage.get("output_tokens"), usage.get("fallback", False))


def summary() -> list[dict[str, Any]]:
    with sqlite3.connect(METRICS_DB) as conn:
        rows = conn.execute("""SELECT stage, COUNT(*), ROUND(AVG(elapsed_ms)),
                             SUM(COALESCE(input_tokens, 0)), SUM(COALESCE(output_tokens, 0)), SUM(fallback)
                             FROM calls GROUP BY stage ORDER BY stage""").fetchall()
    return [{"stage": stage, "calls": calls, "average_ms": average_ms,
             "input_tokens": input_tokens, "output_tokens": output_tokens, "fallback_count": fallback_count}
            for stage, calls, average_ms, input_tokens, output_tokens, fallback_count in rows]


initialize()
