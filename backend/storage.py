import io
import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import DATA_DIR, MAX_ROWS
from backend.dates import ambiguous_example, as_text, read_dates
from backend.models import AnalysisPlan, ColumnProfile, DatasetProfile, MetadataRequest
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
            CREATE TABLE IF NOT EXISTS agent_events (
              id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, parent_id INTEGER,
              stage TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
              elapsed_ms INTEGER, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS agent_events_run ON agent_events(run_id, id);
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
        for name in ("root_prompt", "revisions", "planning_report", "execution_report", "sources"):
            if name not in columns:
                conn.execute(f"ALTER TABLE runs ADD COLUMN {name} TEXT")

        columns = {row["name"] for row in conn.execute("PRAGMA table_info(datasets)")}
        if "archived" not in columns:
            conn.execute("ALTER TABLE datasets ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
        conn.execute("""CREATE TABLE IF NOT EXISTS session_datasets (
            session_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
            PRIMARY KEY(session_id, dataset_id))""")
        # One-time migration. Never repopulate links removed by a user on later startups.
        conn.execute("CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY)")
        if not conn.execute("SELECT 1 FROM migrations WHERE name='session_sources'").fetchone():
            conn.execute("INSERT OR IGNORE INTO session_datasets SELECT id, dataset_id FROM sessions WHERE dataset_id != ''")
            conn.execute("INSERT INTO migrations VALUES ('session_sources')")
            for row in conn.execute("SELECT id, session_id FROM runs WHERE sources IS NULL").fetchall():
                sources = _session_sources(conn, row["session_id"])
                conn.execute("UPDATE runs SET sources=? WHERE id=?", (json.dumps(sources, ensure_ascii=False), row["id"]))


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
            # Keep the original text unless its dates have one certain reading.
            text = as_text(frame[col])
            converted = read_dates(text)
            frame[col] = text if converted is None else converted
    return frame, sheet


def save_dataset(frame: pd.DataFrame, name: str, sheet: str | None) -> DatasetProfile:
    dataset_id = uuid.uuid4().hex
    path = DATA_DIR / f"{dataset_id}.parquet"
    frame.to_parquet(path, index=False)
    profile = profile_frame(frame, dataset_id, name, sheet)
    with connect() as conn:
        conn.execute("INSERT INTO datasets (id, name, sheet, path, profile) VALUES (?, ?, ?, ?, ?)",
                     (dataset_id, name, sheet, str(path), profile.model_dump_json()))
    return profile


def get_dataset(dataset_id: str) -> tuple[pd.DataFrame, DatasetProfile]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if not row:
        raise KeyError("找不到資料集")
    profile = _with_roles(DatasetProfile.model_validate_json(row["profile"]))
    profile.archived = bool(row["archived"])
    return pd.read_parquet(row["path"]), profile


def list_datasets() -> list[DatasetProfile]:
    with connect() as conn:
        rows = conn.execute("SELECT profile FROM datasets WHERE archived=0 ORDER BY rowid DESC").fetchall()
    return [_with_roles(DatasetProfile.model_validate_json(row["profile"])) for row in rows]


class ConflictError(ValueError):
    pass


def _profile(conn, dataset_id: str) -> DatasetProfile:
    row = conn.execute("SELECT profile, archived FROM datasets WHERE id=?", (dataset_id,)).fetchone()
    if not row:
        raise KeyError("找不到資料集")
    profile = _with_roles(DatasetProfile.model_validate_json(row["profile"]))
    profile.archived = bool(row["archived"])
    return profile


def _editable(conn, dataset_id):
    profile = _profile(conn, dataset_id)
    if profile.archived:
        raise ConflictError("資料已封存，請移除該來源或重新上傳")
    return profile


def _save_profile(conn, profile):
    conn.execute("UPDATE datasets SET profile=? WHERE id=?", (profile.model_dump_json(), profile.id))


def change_metadata(dataset_id: str, payload: MetadataRequest) -> DatasetProfile:
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        profile = _editable(conn, dataset_id)
        if profile.version != payload.version:
            raise ConflictError("資料已被修改，請重新載入後再保存說明")
        columns = {c.name: c for c in profile.columns}
        if len({c.name for c in payload.columns}) != len(payload.columns):
            raise ValueError("欄位說明不可重複")
        for item in payload.columns:
            if item.name not in columns:
                raise ValueError("找不到欄位")
            for key in ("description", "unit", "codes"):
                setattr(columns[item.name], key, getattr(item, key))
        profile.description = payload.description
        profile.version += 1
        _save_profile(conn, profile)
    return profile


def _to_dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_string_dtype(series):
        converted = read_dates(as_text(series))
        if converted is not None:
            return converted
        if example := ambiguous_example(series):
            raise ValueError(f"日期順序有歧義，例如 {example}；請保留文字型別，並在欄位意義寫明日、月、年的順序")
    return pd.to_datetime(series, errors="coerce")


def change_type(dataset_id: str, column: str, dtype: str) -> DatasetProfile:
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        profile = _editable(conn, dataset_id)
        row = conn.execute("SELECT path FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        frame = pd.read_parquet(row["path"])
        if column not in frame:
            raise ValueError("找不到欄位")
        converted = (pd.to_numeric(frame[column], errors="coerce") if dtype == "number" else
                     _to_dates(frame[column]) if dtype == "date" else
                     frame[column].astype("string"))
        if frame[column].notna().any() and not converted.notna().any():
            raise ValueError("此欄位無法轉成指定型別")
        frame[column] = converted
        new_profile = profile_frame(frame, dataset_id, profile.name, profile.sheet, profile.version + 1,
                                    prior_roles={c.name: c.role for c in profile.columns if c.name != column})
        new_profile.description = profile.description
        prior = {c.name: c for c in profile.columns}
        for c in new_profile.columns:
            for key in ("description", "unit", "codes"):
                setattr(c, key, getattr(prior[c.name], key))
        path = DATA_DIR / f"{dataset_id}-{uuid.uuid4().hex}.parquet"
        frame.to_parquet(path, index=False)
        conn.execute("UPDATE datasets SET path=? WHERE id=?", (str(path), dataset_id))
        _save_profile(conn, new_profile)
    return new_profile


def change_role(dataset_id: str, column: str, role: str) -> DatasetProfile:
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        profile = _editable(conn, dataset_id)
        selected = next((c for c in profile.columns if c.name == column), None)
        if selected is None:
            raise ValueError("找不到欄位")
        if role == "measure" and selected.dtype != "number":
            raise ValueError("只有數值欄位可以設為數值指標")
        selected.role = role
        profile.version += 1
        _save_profile(conn, profile)
    return profile


ACTIVE_STATUSES = ("planning", "awaiting_confirmation", "running")


def delete_dataset(dataset_id: str) -> None:
    """Archive without deleting history, exports, or source files."""
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _profile(conn, dataset_id)
        rows = conn.execute("SELECT status, sources FROM runs WHERE status IN (?, ?, ?)", ACTIVE_STATUSES).fetchall()
        if any(any(s["id"] == dataset_id for s in json.loads(r["sources"] or "[]")) for r in rows):
            raise ConflictError("分析進行中或等待確認，請先完成或取消計畫再封存資料")
        conn.execute("UPDATE datasets SET archived=1 WHERE id=?", (dataset_id,))


def dataset_run_ids(dataset_id: str) -> list[str]:
    with connect() as conn:
        rows = conn.execute("SELECT id, sources FROM runs").fetchall()
    return [r["id"] for r in rows if any(s["id"] == dataset_id for s in json.loads(r["sources"] or "[]"))]


def _session_sources(conn, session_id: str) -> list[dict]:
    rows = conn.execute("SELECT dataset_id FROM session_datasets WHERE session_id=? ORDER BY rowid", (session_id,)).fetchall()
    return [dict(_profile(conn, r["dataset_id"]).model_dump(), source=f"data_{r['dataset_id']}") for r in rows]


def _check_session(conn, session_id):
    if not conn.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone():
        raise KeyError("找不到對話")


def _check_idle(conn, session_id):
    if conn.execute("SELECT 1 FROM runs WHERE session_id=? AND status IN (?, ?, ?)",
                    (session_id, *ACTIVE_STATUSES)).fetchone():
        raise ConflictError("請先完成或取消目前的分析計畫")


def _set_sources(conn, session_id, dataset_ids):
    if len(set(dataset_ids)) != len(dataset_ids):
        raise ValueError("資料集不可重複")
    for dataset_id in dataset_ids:
        _editable(conn, dataset_id)
    conn.execute("DELETE FROM session_datasets WHERE session_id=?", (session_id,))
    conn.executemany("INSERT INTO session_datasets VALUES (?, ?)", [(session_id, d) for d in dataset_ids])
    # Keep the legacy column for existing clients; empty conversations use an empty string.
    conn.execute("UPDATE sessions SET dataset_id=? WHERE id=?", (next(iter(dataset_ids), ""), session_id))


def create_session(dataset_id: str | list[str] = "") -> str:
    dataset_ids = ([dataset_id] if dataset_id else []) if isinstance(dataset_id, str) else dataset_id
    session_id = uuid.uuid4().hex
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO sessions (id, dataset_id) VALUES (?, '')", (session_id,))
        _set_sources(conn, session_id, dataset_ids)
    return session_id


def change_session_sources(session_id: str, dataset_ids: list[str]) -> dict:
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _check_session(conn, session_id)
        _check_idle(conn, session_id)
        _set_sources(conn, session_id, dataset_ids)
    return get_session(session_id)


def delete_session(session_id: str) -> list[str]:
    """Permanently delete an idle conversation and all run-scoped application records."""
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _check_session(conn, session_id)
        _check_idle(conn, session_id)
        run_ids = [row["id"] for row in conn.execute(
            "SELECT id FROM runs WHERE session_id=?", (session_id,)).fetchall()]
        conn.execute("""DELETE FROM agent_events WHERE run_id IN
                     (SELECT id FROM runs WHERE session_id=?)""", (session_id,))
        conn.execute("DELETE FROM runs WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM session_datasets WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    return run_ids


def list_sessions() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("""SELECT s.*, COALESCE((SELECT COALESCE(root_prompt, prompt) FROM runs WHERE session_id=s.id
            ORDER BY created_at, rowid LIMIT 1), '新對話') AS title FROM sessions s ORDER BY created_at DESC, rowid DESC""").fetchall()
        links: dict[str, list[str]] = {}
        for link in conn.execute("SELECT session_id, dataset_id FROM session_datasets ORDER BY rowid"):
            links.setdefault(link["session_id"], []).append(link["dataset_id"])
        return [dict(r, dataset_ids=links.get(r["id"], [])) for r in rows]


def get_session(session_id: str) -> dict[str, Any]:
    with connect() as conn:
        conn.execute("BEGIN")
        _check_session(conn, session_id)
        session = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        sources = _session_sources(conn, session_id)
        runs = conn.execute("SELECT * FROM runs WHERE session_id=? ORDER BY created_at, rowid", (session_id,)).fetchall()
    return dict(session, dataset_ids=[s["id"] for s in sources], datasets=sources,
                runs=[_run_record(row) for row in runs])


def _legacy_context(prompt: str) -> tuple[str, list[str]]:
    lines = prompt.splitlines()
    first = lines[0] if lines else prompt
    while first.startswith("原始需求："):
        first = first.removeprefix("原始需求：")
    revisions = [line.removeprefix("修改要求：") for line in lines[1:]
                 if line.startswith("修改要求：")]
    return first, revisions


def _run_record(row: sqlite3.Row) -> dict[str, Any]:
    record = {key: json.loads(row[key]) if key in ("plan", "result", "revisions", "planning_report", "execution_report", "sources") and row[key] else row[key]
              for key in dict(row)}
    if record["root_prompt"]:
        root, revisions = record["root_prompt"], record["revisions"] or []
    else:
        root, revisions = _legacy_context(record["prompt"])
    record["root_prompt"] = root
    record["revisions"] = revisions
    record["display_prompt"] = f"修改要求：{revisions[-1]}" if revisions else root
    report = record.get("planning_report") or {}
    record["clarification_options"] = report.get("clarification_options", [])
    record["clarification_questions"] = report.get("clarification_questions", [])
    if record["plan"]:
        record["plan"] = upgrade_legacy_survival_rate(AnalysisPlan.model_validate(record["plan"])).model_dump()
    return record


def create_run(session_id: str, prompt: str, root_prompt: str | None = None,
               revisions: list[str] | None = None, *, supersede: str | None = None,
               allow_multiple: bool = True) -> str:
    run_id = uuid.uuid4().hex
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _check_session(conn, session_id)
        sources = _session_sources(conn, session_id)
        if not sources:
            raise ValueError("請先加入資料集")
        if any(s["archived"] for s in sources):
            raise ConflictError("對話含已封存資料，請先移除該來源")
        if len(sources) > 1 and not allow_multiple:
            raise ValueError("多表分析需要真實 Agent 模式")
        if supersede:
            row = conn.execute("SELECT status, session_id FROM runs WHERE id=?", (supersede,)).fetchone()
            if not row or row["session_id"] != session_id or row["status"] not in ("awaiting_confirmation", "needs_clarification"):
                raise ConflictError("計畫目前無法修改")
            conn.execute("UPDATE runs SET status='superseded' WHERE id=?", (supersede,))
        _check_idle(conn, session_id)
        conn.execute("""INSERT INTO runs (id, session_id, prompt, status, root_prompt, revisions, sources)
                     VALUES (?, ?, ?, ?, ?, ?, ?)""",
                     (run_id, session_id, prompt, "planning", root_prompt or prompt,
                      json.dumps(revisions or [], ensure_ascii=False), json.dumps(sources, ensure_ascii=False)))
    return run_id


def claim_confirmation(run_id: str, approved: bool) -> dict:
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            raise KeyError("找不到分析")
        if row["status"] != "awaiting_confirmation":
            raise ConflictError("計畫目前無法確認")
        conn.execute("UPDATE runs SET status=? WHERE id=?", ("running" if approved else "cancelled", run_id))
    return _run_record(row)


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


def update_run_if_status(run_id: str, expected_status: str, **fields: Any) -> bool:
    """Finish a worker only if the run still belongs to that lifecycle stage."""
    allowed = {"status", "plan", "result", "error", "prompt", "planning_report", "execution_report"}
    if not fields or set(fields) - allowed:
        raise ValueError("無效的更新欄位")
    fields = {key: json.dumps(value, ensure_ascii=False)
              if key in ("plan", "result", "planning_report", "execution_report") and value is not None
              else value for key, value in fields.items()}
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with connect() as conn:
        cursor = conn.execute(
            f"UPDATE runs SET {assignments} WHERE id = ? AND status = ?",
            (*fields.values(), run_id, expected_status),
        )
    return cursor.rowcount == 1


def recover_interrupted_runs() -> int:
    """Fail jobs whose worker disappeared; confirmation waits remain resumable."""
    message = "服務曾在分析工作執行期間停止；請使用修改或重試重新建立計畫"
    with connect() as conn:
        cursor = conn.execute(
            "UPDATE runs SET status='failed', error=? WHERE status IN ('planning', 'running')",
            (message,),
        )
    return cursor.rowcount


initialize()
