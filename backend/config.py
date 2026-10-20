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
COMPOSABLE_TOOLS = os.getenv("COMPOSABLE_TOOLS", "true").lower() == "true"
ANALYTICAL_CONTRACTS_ENABLED = os.getenv("ANALYTICAL_CONTRACTS_ENABLED", "true").lower() == "true"
JEV_ENABLED = os.getenv("JEV_ENABLED", "false").lower() == "true"
JEV_CONFIDENCE = float(os.getenv("JEV_CONFIDENCE", "0.8"))
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
LLM_CONFIGURED = bool(os.getenv("OPENAI_API_KEY"))
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_ROWS = 200_000

COLUMN_AI_SUGGESTIONS_ENABLED = os.getenv("COLUMN_AI_SUGGESTIONS_ENABLED", "false").lower() == "true"
