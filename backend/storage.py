import io
import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import DATA_DIR, MAX_ROWS
from backend.models import AnalysisPlan, ColumnProfile, DatasetProfile
from backend.plan_compat import upgrade_legacy_survival_rate

DB_PATH = DATA_DIR / "app.sqlite3"


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def initialize() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, sheet TEXT,
              path TEXT NOT NULL, profile TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
              id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS runs (
              id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
              prompt TEXT NOT NULL, status TEXT NOT NULL,
              plan TEXT, result TEXT, error TEXT,
              root_prompt TEXT, revisions TEXT,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
        for name in ("root_prompt", "revisions", "planning_report", "execution_report"):
            if name not in columns:
                conn.execute(f"ALTER TABLE runs ADD COLUMN {name} TEXT")


def _plain(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def records(frame: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    if limit is not None:
        frame = frame.head(limit)
    return [{str(k): _plain(v) for k, v in row.items()} for row in frame.to_dict("records")]


def _infer_role(name: str, dtype: str, unique: int, rows: int) -> str:
    lowered = name.lower()
    tokens = set(re.findall(r"[a-z]+", lowered))
    if (lowered == "id" or lowered.endswith("_id") or name.endswith(("Id", "ID"))
            or lowered in {"customerid", "passengerid", "recordid", "userid", "orderid", "productid"}
            or any(term in name for term in ("編號", "序號", "識別碼", "流水號"))):
        return "identifier"
    if dtype != "number":
        return "category"
    category_terms = {"class", "category", "type", "code", "flag", "status", "survived", "sex", "gender",
                      "grade", "level", "pclass"}
    if tokens & category_terms or lowered.endswith(("class", "code", "flag", "status")):
        return "category"
    if rows >= 20 and unique <= 12 and unique / rows <= 0.1:
        return "category"
    return "measure"


def _with_roles(profile: DatasetProfile) -> DatasetProfile:
    for column in profile.columns:
        if column.role is None:
            column.role = _infer_role(column.name, column.dtype, column.unique, profile.rows)
    return profile


def profile_frame(frame: pd.DataFrame, dataset_id: str, name: str, sheet: str | None,
                  version: int = 1, prior_roles: dict[str, str] | None = None) -> DatasetProfile:
    columns = []
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            dtype = "date"
        elif pd.api.types.is_numeric_dtype(series):
            dtype = "number"
        else:
            dtype = "text"
        sample = [str(v)[:80] for v in series.dropna().drop_duplicates().head(3)]
        unique = int(series.nunique(dropna=True))
        role = (prior_roles or {}).get(col) or _infer_role(col, dtype, unique, len(frame))
        columns.append(ColumnProfile(name=col, dtype=dtype, missing=int(series.isna().sum()),
                                     unique=unique, sample=sample, role=role))
    return DatasetProfile(id=dataset_id, name=name, sheet=sheet, version=version, rows=len(frame),
                          columns=columns, preview=records(frame, 8))


def _unique_columns(columns: list[Any]) -> list[str]:
    seen: dict[str, int] = {}
    output = []
    for index, original in enumerate(columns):
        base = str(original).strip() or f"column_{index + 1}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        output.append(base if count == 1 else f"{base}_{count}")
    return output


def parse_upload(data: bytes, filename: str, sheet: str | None) -> tuple[pd.DataFrame, str | None]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        if sheet:
            raise ValueError("CSV 不需要指定工作表")
        error = None
        for encoding in ("utf-8-sig", "big5"):
            try:
                frame = pd.read_csv(io.BytesIO(data), encoding=encoding, nrows=MAX_ROWS + 1)
                break
            except UnicodeDecodeError as exc:
                error = exc
        else:
            raise ValueError("CSV 編碼無法辨識，請使用 UTF-8 或 Big5") from error
    elif suffix in (".xlsx", ".xls"):
        book = pd.ExcelFile(io.BytesIO(data))
        if sheet and sheet not in book.sheet_names:
            raise ValueError("找不到指定的工作表")
        sheet = sheet or book.sheet_names[0]
        frame = pd.read_excel(book, sheet_name=sheet, nrows=MAX_ROWS + 1)
    else:
        raise ValueError("只支援 CSV、XLSX、XLS 檔案")
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("檔案沒有可分析的資料")
    if len(frame) > MAX_ROWS:
        raise ValueError("單張表最多 20 萬列")
    frame.columns = _unique_columns(list(frame.columns))
    for col in frame.columns:
        if frame[col].dtype == "object" and any(term in col.lower() for term in ("date", "time", "日期", "時間")):
            converted = pd.to_datetime(frame[col], errors="coerce")
            if converted.notna().sum() >= max(1, int(frame[col].notna().sum() * 0.8)):
                frame[col] = converted
    return frame, sheet


def save_dataset(frame: pd.DataFrame, name: str, sheet: str | None) -> DatasetProfile:
    dataset_id = uuid.uuid4().hex
    path = DATA_DIR / f"{dataset_id}.parquet"
    frame.to_parquet(path, index=False)
    profile = profile_frame(frame, dataset_id, name, sheet)
    with connect() as conn:
        conn.execute("INSERT INTO datasets VALUES (?, ?, ?, ?, ?)",
                     (dataset_id, name, sheet, str(path), profile.model_dump_json()))
    return profile


def get_dataset(dataset_id: str) -> tuple[pd.DataFrame, DatasetProfile]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if not row:
        raise KeyError("找不到資料集")
    return pd.read_parquet(row["path"]), _with_roles(DatasetProfile.model_validate_json(row["profile"]))


def list_datasets() -> list[DatasetProfile]:
    with connect() as conn:
        rows = conn.execute("SELECT profile FROM datasets ORDER BY rowid DESC").fetchall()
    return [_with_roles(DatasetProfile.model_validate_json(row["profile"])) for row in rows]


def change_type(dataset_id: str, column: str, dtype: str) -> DatasetProfile:
    frame, profile = get_dataset(dataset_id)
    if column not in frame:
        raise ValueError("找不到欄位")
    if dtype == "number":
        converted = pd.to_numeric(frame[column], errors="coerce")
    elif dtype == "date":
        converted = pd.to_datetime(frame[column], errors="coerce")
    else:
        converted = frame[column].astype("string")
    if frame[column].notna().any() and not converted.notna().any():
        raise ValueError("此欄位無法轉成指定型別")
    frame[column] = converted
    prior_roles = {c.name: c.role for c in profile.columns if c.name != column}
    new_profile = profile_frame(frame, dataset_id, profile.name, profile.sheet,
                                profile.version + 1, prior_roles=prior_roles)
    with connect() as conn:
        row = conn.execute("SELECT path FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        frame.to_parquet(row["path"], index=False)
        conn.execute("UPDATE datasets SET profile = ? WHERE id = ?",
                     (new_profile.model_dump_json(), dataset_id))
    return new_profile


def change_role(dataset_id: str, column: str, role: str) -> DatasetProfile:
    _, profile = get_dataset(dataset_id)
    selected = next((item for item in profile.columns if item.name == column), None)
    if selected is None:
        raise ValueError("找不到欄位")
    if role == "measure" and selected.dtype != "number":
        raise ValueError("只有數值欄位可以設為數值指標")
    selected.role = role
    profile.version += 1
    with connect() as conn:
        conn.execute("UPDATE datasets SET profile = ? WHERE id = ?",
                     (profile.model_dump_json(), dataset_id))
    return profile


def delete_dataset(dataset_id: str) -> None:
    with connect() as conn:
        row = conn.execute("SELECT path FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not row:
            raise KeyError("找不到資料集")
        run_rows = conn.execute("SELECT result FROM runs WHERE session_id IN (SELECT id FROM sessions WHERE dataset_id = ?)",
                                (dataset_id,)).fetchall()
        conn.execute("DELETE FROM runs WHERE session_id IN (SELECT id FROM sessions WHERE dataset_id = ?)", (dataset_id,))
        conn.execute("DELETE FROM sessions WHERE dataset_id = ?", (dataset_id,))
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
    Path(row["path"]).unlink(missing_ok=True)
    for run in run_rows:
        if run["result"]:
            for chart in json.loads(run["result"]).get("charts", []):
                (DATA_DIR / f"chart-{chart['id']}.csv").unlink(missing_ok=True)


def dataset_run_ids(dataset_id: str) -> list[str]:
    with connect() as conn:
        rows = conn.execute("SELECT id FROM runs WHERE session_id IN (SELECT id FROM sessions WHERE dataset_id = ?)",
                            (dataset_id,)).fetchall()
    return [row["id"] for row in rows]


def create_session(dataset_id: str) -> str:
    get_dataset(dataset_id)
    session_id = uuid.uuid4().hex
    with connect() as conn:
        conn.execute("INSERT INTO sessions (id, dataset_id) VALUES (?, ?)", (session_id, dataset_id))
    return session_id


def get_session(session_id: str) -> dict[str, Any]:
    with connect() as conn:
        session = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not session:
            raise KeyError("找不到對話")
        runs = conn.execute("SELECT * FROM runs WHERE session_id = ? ORDER BY created_at, rowid", (session_id,)).fetchall()
    return {"id": session["id"], "dataset_id": session["dataset_id"],
            "runs": [_run_record(row) for row in runs]}


def _legacy_context(prompt: str) -> tuple[str, list[str]]:
    lines = prompt.splitlines()
    first = lines[0] if lines else prompt
    while first.startswith("原始需求："):
        first = first.removeprefix("原始需求：")
    revisions = [line.removeprefix("修改要求：") for line in lines[1:]
                 if line.startswith("修改要求：")]
    return first, revisions


def _run_record(row: sqlite3.Row) -> dict[str, Any]:
    record = {key: json.loads(row[key]) if key in ("plan", "result", "revisions", "planning_report", "execution_report") and row[key] else row[key]
              for key in dict(row)}
    if record["root_prompt"]:
        root, revisions = record["root_prompt"], record["revisions"] or []
    else:
        root, revisions = _legacy_context(record["prompt"])
    record["root_prompt"] = root
    record["revisions"] = revisions
    record["display_prompt"] = f"修改要求：{revisions[-1]}" if revisions else root
    if record["plan"]:
        record["plan"] = upgrade_legacy_survival_rate(AnalysisPlan.model_validate(record["plan"])).model_dump()
    return record


def create_run(session_id: str, prompt: str, root_prompt: str | None = None,
               revisions: list[str] | None = None) -> str:
    get_session(session_id)
    run_id = uuid.uuid4().hex
    with connect() as conn:
        conn.execute("INSERT INTO runs (id, session_id, prompt, status, root_prompt, revisions) VALUES (?, ?, ?, ?, ?, ?)",
                     (run_id, session_id, prompt, "planning", root_prompt or prompt,
                      json.dumps(revisions or [], ensure_ascii=False)))
    return run_id


def get_run(run_id: str) -> dict[str, Any]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if not row:
        raise KeyError("找不到分析")
    return _run_record(row)


def update_run(run_id: str, **fields: Any) -> None:
    allowed = {"status", "plan", "result", "error", "prompt", "planning_report", "execution_report"}
    if not fields or set(fields) - allowed:
        raise ValueError("無效的更新欄位")
    fields = {key: json.dumps(value, ensure_ascii=False) if key in ("plan", "result", "planning_report", "execution_report") and value is not None else value
              for key, value in fields.items()}
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with connect() as conn:
        conn.execute(f"UPDATE runs SET {assignments} WHERE id = ?", (*fields.values(), run_id))


initialize()
