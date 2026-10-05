from pathlib import Path

from backend.config import configure_environment


def test_env_file_takes_priority_over_stale_process_values(tmp_path: Path, monkeypatch) -> None:
    config_file = tmp_path / ".env"
    config_file.write_text("DEMO_MODE=false\nOPENAI_MODEL=from-file\n")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setenv("DEMO_MODE", "true")

    configure_environment(config_file)

    import os

    assert os.environ["OPENAI_MODEL"] == "from-file"
    assert os.environ["DEMO_MODE"] == "false"
