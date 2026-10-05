from typing import Any, Literal

from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    missing: int
    unique: int
    sample: list[str]
    role: Literal["measure", "category", "identifier"] | None = None


class DatasetProfile(BaseModel):
    id: str
    name: str
    sheet: str | None = None
    version: int = 1
    rows: int
    columns: list[ColumnProfile]
    preview: list[dict[str, Any]]


class FilterSpec(BaseModel):
    column: str
    op: Literal["eq", "ne", "gt", "ge", "lt", "le", "contains"] = "eq"
    value: str


class ChartSpec(BaseModel):
    title: str
    chart_type: Literal["line", "bar", "scatter", "histogram", "box", "heatmap", "pie", "pivot"]
    x: str | None = None
    y: str | None = None
    series: str | None = None
    columns: list[str] | None = None
    bar_mode: Literal["group", "stack"] = "group"
    aggregation: Literal["sum", "mean", "count", "median", "none"] = "none"
    transform: Literal["none", "share", "growth", "rate"] = "none"
    rate_filter: FilterSpec | None = None
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    top_n: int | None = Field(default=None, ge=1, le=50)
    filters: list[FilterSpec] = Field(default_factory=list)
    rationale: str = ""


class AnalysisPlan(BaseModel):
    goal: str
    dataset_version: int = 1
    steps: list[str]
    charts: list[ChartSpec] = Field(min_length=1, max_length=3)
    clarification: str | None = None


class ChartResult(BaseModel):
    id: str
    title: str
    figure: dict[str, Any]
    table: list[dict[str, Any]]
    summary: dict[str, Any]


class AnalysisResult(BaseModel):
    answer: str
    charts: list[ChartResult]
    limitations: list[str] = Field(default_factory=list)
    plan: AnalysisPlan


class MessageRequest(BaseModel):
    session_id: str
    text: str = Field(min_length=1, max_length=4000)


class ConfirmRequest(BaseModel):
    approved: bool


class ReviseRequest(BaseModel):
    instructions: str = Field(min_length=1, max_length=4000)


class TypeRequest(BaseModel):
    column: str
    dtype: Literal["text", "number", "date"]


class RoleRequest(BaseModel):
    column: str
    role: Literal["measure", "category", "identifier"]
