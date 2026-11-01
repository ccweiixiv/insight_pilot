import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.getenv("INSIGHT_ENV_FILE", str(PROJECT_ROOT / ".env"))).resolve()


def configure_environment(path: Path = ENV_FILE) -> None:
    """Use the selected .env file as the source of truth when it exists."""
    load_dotenv(path, override=True)


configure_environment()
DATA_DIR = Path(os.getenv("DATA_DIR", ".data")).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"
JEV_ENABLED = os.getenv("JEV_ENABLED", "false").lower() == "true"
JEV_CONFIDENCE = float(os.getenv("JEV_CONFIDENCE", "0.8"))
LLM_BACKEND = os.getenv("LLM_BACKEND", "openai").strip().lower()
if LLM_BACKEND not in {"openai", "codex"}:
    raise ValueError("LLM_BACKEND 必須是 openai 或 codex")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
CODEX_MODEL = os.getenv("CODEX_MODEL", "").strip() or None
CODEX_REASONING_EFFORT = os.getenv("CODEX_REASONING_EFFORT", "").strip().lower() or None
CODEX_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}
if CODEX_REASONING_EFFORT not in CODEX_REASONING_EFFORTS | {None}:
    raise ValueError(
        "CODEX_REASONING_EFFORT 必須留空或為 " + "、".join(sorted(CODEX_REASONING_EFFORTS))
    )
CODEX_TIMEOUT_SECONDS = float(os.getenv("CODEX_TIMEOUT_SECONDS", "120"))
if CODEX_TIMEOUT_SECONDS <= 0:
    raise ValueError("CODEX_TIMEOUT_SECONDS 必須大於 0")
AGENT_RUN_TIMEOUT_SECONDS = float(os.getenv("AGENT_RUN_TIMEOUT_SECONDS", "300"))
if AGENT_RUN_TIMEOUT_SECONDS <= 0:
    raise ValueError("AGENT_RUN_TIMEOUT_SECONDS 必須大於 0")
AGENT_MAX_WORKERS = int(os.getenv("AGENT_MAX_WORKERS", "2"))
if not 1 <= AGENT_MAX_WORKERS <= 16:
    raise ValueError("AGENT_MAX_WORKERS 必須介於 1 到 16")
# Retained for compatibility with existing callers and tests. Codex readiness is checked
# through the SDK because a cached login cannot be inferred safely from environment variables.
LLM_CONFIGURED = bool(os.getenv("OPENAI_API_KEY")) if LLM_BACKEND == "openai" else True
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_ROWS = 200_000

COLUMN_AI_SUGGESTIONS_ENABLED = os.getenv("COLUMN_AI_SUGGESTIONS_ENABLED", "false").lower() == "true"
