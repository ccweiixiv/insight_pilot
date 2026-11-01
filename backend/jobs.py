"""Bounded background jobs with a cooperative whole-run deadline."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from backend.config import AGENT_MAX_WORKERS, AGENT_RUN_TIMEOUT_SECONDS
from backend.metrics import record, timer


class RunTimeoutError(TimeoutError):
    """The planning or execution job exceeded its shared wall-clock budget."""


_deadline: ContextVar[float | None] = ContextVar("agent_run_deadline", default=None)
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def remaining_seconds(default: float | None = None) -> float | None:
    deadline = _deadline.get()
    return default if deadline is None else max(0.0, deadline - time.monotonic())


def check_deadline() -> None:
    remaining = remaining_seconds()
    if remaining is not None and remaining <= 0:
        raise RunTimeoutError(f"分析工作超過 {AGENT_RUN_TIMEOUT_SECONDS:g} 秒，已停止")


@contextmanager
def run_deadline(seconds: float | None = None) -> Iterator[None]:
    seconds = AGENT_RUN_TIMEOUT_SECONDS if seconds is None else seconds
    token = _deadline.set(time.monotonic() + seconds)
    try:
        yield
        check_deadline()
    finally:
        _deadline.reset(token)


def _pool() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=AGENT_MAX_WORKERS,
                                           thread_name_prefix="insight-agent")
        return _executor


def submit_job(stage: str, function: Callable[..., Any], *args: Any) -> Future:
    queued_at = time.perf_counter()

    def run() -> Any:
        record(f"job_queue_{stage}", round((time.perf_counter() - queued_at) * 1000))
        try:
            with timer(f"job_{stage}"), run_deadline():
                return function(*args)
        except RunTimeoutError:
            record(f"job_timeout_{stage}", 0)
            raise

    return _pool().submit(run)


def shutdown_jobs() -> None:
    global _executor
    with _executor_lock:
        executor, _executor = _executor, None
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)
