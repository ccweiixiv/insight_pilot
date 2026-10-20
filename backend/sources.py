"""Load a coherent, version-checked collection without combining unrelated rows."""
import json

import pandas as pd

from backend.models import DatasetProfile
from backend.planning import data_summary
from backend.storage import ConflictError, _with_roles, connect


def load_sources(snapshots: list[dict]):
    frames, profiles, summaries = {}, {}, {}
    total_cells = 0
    with connect() as conn:
        conn.execute("BEGIN")
        for snapshot in snapshots:
            row = conn.execute("SELECT * FROM datasets WHERE id=?", (snapshot["id"],)).fetchone()
            if not row or row["archived"]:
                raise ConflictError("資料已封存，請移除該來源後重新規劃")
            profile = _with_roles(DatasetProfile.model_validate_json(row["profile"]))
            if profile.version != snapshot["version"]:
                raise ConflictError("資料或欄位說明、欄位型別已變更，請重新產生分析計畫")
            total_cells += profile.rows * len(profile.columns)
            if len(snapshots) > 1 and (profile.rows > 1_000_000 or profile.rows * len(profile.columns) > 4_000_000
                                      or total_cells > 12_000_000):
                raise ValueError("多來源超過資料資源限制")
            # Type edits write a new parquet path, so this read cannot mix revisions.
            frame = pd.read_parquet(row["path"])
            source = snapshot["source"]
            if len(snapshots) > 1:
                names = {c.name: f"{source}::{c.name}" for c in profile.columns}
                frame = frame.rename(columns=names)
                profile = profile.model_copy(deep=True)
                for column in profile.columns:
                    column.name = names[column.name]
            frames[source], profiles[source] = frame, profile
            summaries[source] = data_summary(frame, profile)
    if len(snapshots) > 1:
        if any(len(f) > 1_000_000 or f.size > 4_000_000 for f in frames.values()):
            raise ValueError("來源超過單表資源限制")
        if sum(f.size for f in frames.values()) > 12_000_000:
            raise ValueError("多來源合計超過 1,200 萬儲存格")
    return frames, profiles, summaries


def run_sources(run_id: str) -> list[dict]:
    with connect() as conn:
        row = conn.execute("SELECT sources FROM runs WHERE id=?", (run_id,)).fetchone()
    return json.loads(row["sources"] or "[]") if row else []
