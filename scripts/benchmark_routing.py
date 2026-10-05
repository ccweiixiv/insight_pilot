"""Compare chart-planning latency with and without Jev on one uploaded dataset.

Run: uv run python -m scripts.benchmark_routing DATASET_ID '你的分析問題' --repeat 3
Requires OPENAI_API_KEY and TYPESAFE_API_KEY in the environment.
"""

import argparse
import os
import statistics
import time
import uuid

from backend import agent
from backend.storage import create_session, get_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_id")
    parser.add_argument("question")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("TYPESAFE_API_KEY"):
        parser.error("OPENAI_API_KEY and TYPESAFE_API_KEY are required")
    get_dataset(args.dataset_id)
    session_id = create_session(args.dataset_id)
    agent.DEMO_MODE = False
    for enabled in (False, True):
        agent.JEV_ENABLED = enabled
        times: list[float] = []
        charts: list[str] = []
        for _ in range(args.repeat):
            started = time.perf_counter()
            state = agent.start_run(uuid.uuid4().hex, session_id, args.dataset_id, args.question)
            times.append((time.perf_counter() - started) * 1000)
            charts.append(", ".join(c["chart_type"] for c in state["plan"]["charts"]))
        label = "Jev on" if enabled else "Jev off"
        print(f"{label}: mean={statistics.mean(times):.0f} ms, median={statistics.median(times):.0f} ms")
        print(f"  selected charts: {' | '.join(charts)}")
    print("Token counts and fallbacks: GET /api/metrics or inspect .data/metrics.sqlite3")


if __name__ == "__main__":
    main()
