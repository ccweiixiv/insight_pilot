import threading
import time

import pandas as pd
import pytest

from backend import jobs, metrics, storage


def test_worker_pool_bounds_concurrency_and_records_queue_time(monkeypatch):
    jobs.shutdown_jobs()
    monkeypatch.setattr(jobs, "AGENT_MAX_WORKERS", 1)
    first_started = threading.Event()
    second_started = threading.Event()
    release = threading.Event()

    def first():
        first_started.set()
        assert release.wait(1)
        return "first"

    def second():
        second_started.set()
        return "second"

    try:
        first_future = jobs.submit_job("planning", first)
        assert first_started.wait(1)
        second_future = jobs.submit_job("planning", second)
        assert not second_started.wait(0.05)
        release.set()
        assert first_future.result(timeout=1) == "first"
        assert second_future.result(timeout=1) == "second"
        stages = {item["stage"]: item for item in metrics.summary()}
        assert stages["job_queue_planning"]["calls"] == 2
        assert stages["job_planning"]["calls"] == 2
    finally:
        release.set()
        jobs.shutdown_jobs()


def test_whole_job_deadline_stops_cooperative_work_and_records_timeout(monkeypatch):
    jobs.shutdown_jobs()
    monkeypatch.setattr(jobs, "AGENT_RUN_TIMEOUT_SECONDS", 0.02)

    def work():
        while True:
            jobs.check_deadline()
            time.sleep(0.005)

    try:
        future = jobs.submit_job("execution", work)
        with pytest.raises(jobs.RunTimeoutError, match="超過 0.02 秒"):
            future.result(timeout=1)
        stages = {item["stage"] for item in metrics.summary()}
        assert "job_timeout_execution" in stages
    finally:
        jobs.shutdown_jobs()


def _run_with_status(status):
    profile = storage.save_dataset(pd.DataFrame({"value": [1]}), f"{status}.csv", None)
    session_id = storage.create_session([profile.id])
    run_id = storage.create_run(session_id, status)
    storage.update_run(run_id, status=status)
    return run_id


def test_startup_recovery_fails_only_interrupted_workers():
    planning = _run_with_status("planning")
    running = _run_with_status("running")
    waiting = _run_with_status("awaiting_confirmation")

    assert storage.recover_interrupted_runs() == 2
    assert storage.get_run(planning)["status"] == "failed"
    assert storage.get_run(running)["status"] == "failed"
    assert "服務曾在分析工作執行期間停止" in storage.get_run(planning)["error"]
    assert storage.get_run(waiting)["status"] == "awaiting_confirmation"


def test_worker_completion_cannot_overwrite_a_newer_status():
    run_id = _run_with_status("planning")
    storage.update_run(run_id, status="failed", error="已由其他生命週期結束")
    updated = storage.update_run_if_status(
        run_id, "planning", status="awaiting_confirmation", plan={"goal": "stale"},
    )
    assert updated is False
    run = storage.get_run(run_id)
    assert run["status"] == "failed"
    assert run["plan"] is None
