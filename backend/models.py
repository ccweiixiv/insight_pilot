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


class AnalysisRequirement(BaseModel):
    """An analytical question, independent of plotting tools and their limits."""

    id: str
    question: str
    kind: str = Field(description="分析目的，如 comparison/trend/distribution/relationship/correlation/forecast")
    dimensions: list[str] = Field(default_factory=list)
    measures: list[str] = Field(default_factory=list)
    aggregation: str = Field(default="none", description="需要的統計方法；不受目前工具限制")
    transform: str = Field(default="none", description="需要的計算，如 growth/share/rate，或其他方法")
    filters: list[FilterSpec] = Field(default_factory=list)
    rate_filter: FilterSpec | None = None
    date_grain: str | None = None
    top_n: int | None = Field(default=None, ge=1)
    requested_presentation: str | None = Field(default=None, description="僅記錄使用者明確指定的呈現方式")


class AnalysisIntent(BaseModel):
    goal: str
    selection_mode: Literal["all", "representative"] = Field(
        default="all", description="all 表示每項都必須完成；representative 僅用於使用者授權自行挑選重點的開放探索，requirements 為候選問題")
    requirements: list[AnalysisRequirement] = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)


class PlanningIssue(BaseModel):
    kind: Literal["missing_tool", "data", "invalid_plan", "intent_mismatch", "no_alternative"]
    requirement_id: str | None = None
    message: str


class PlanningAttempt(BaseModel):
    number: int
    issues: list[PlanningIssue] = Field(default_factory=list)
    presentation: list[str] = Field(default_factory=list)
    workflow: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None


class ChartSpec(BaseModel):
    requirement_id: str | None = None
    title: str
    chart_type: Literal["line", "bar", "scatter", "histogram", "box", "heatmap", "pie", "pivot"]
    x: str | None = None
    y: str | None = None
    series: str | None = None
    columns: list[str] | None = None
    reshape: Literal["none", "binary_indicators"] = "none"
    bar_mode: Literal["group", "stack"] = "group"
    aggregation: Literal["sum", "mean", "count", "median", "none"] = "none"
    transform: Literal["none", "share", "growth", "rate"] = "none"
    rate_filter: FilterSpec | None = None
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    top_n: int | None = Field(default=None, ge=1, le=50)
    filters: list[FilterSpec] = Field(default_factory=list)
    rationale: str = ""


class ToolStep(BaseModel):
    model_config = {"extra": "forbid"}
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,39}$")
    tool: Literal["filter", "select", "group_count", "aggregate", "melt", "join",
                  "arithmetic", "fill_null", "sort", "limit", "date_bucket", "correlation",
                  "shift", "broadcast"]
    inputs: list[str] = Field(min_length=1, max_length=2)
    parameters: dict[str, Any]
    purpose: str = Field(min_length=1)


class WorkflowChart(BaseModel):
    model_config = {"extra": "forbid"}
    source: str
    requirement_ids: list[str] = Field(min_length=1)
    title: str
    chart_type: Literal["bar", "line", "scatter", "histogram", "box", "pie", "pivot"]
    x: str
    y: str | None = None
    series: str | None = None
    percent: bool = False


class ToolWorkflow(BaseModel):
    model_config = {"extra": "forbid"}
    steps: list[ToolStep] = Field(min_length=1, max_length=24)
    outputs: list[WorkflowChart] = Field(min_length=1, max_length=3)
    explanation: str = Field(min_length=1)


class AgentReview(BaseModel):
    model_config = {"extra": "forbid"}
    approved: bool
    reason: str = Field(min_length=1)


class ExecutionRecord(BaseModel):
    step_id: str
    tool: str
    status: Literal["running", "reviewing", "completed", "failed"]
    summary: dict[str, Any] = Field(default_factory=dict)
    review: AgentReview | None = None
    error: str | None = None


class AnalysisPlan(BaseModel):
    goal: str
    dataset_version: int = 1
    steps: list[str]
    charts: list[ChartSpec] = Field(min_length=1, max_length=3)
    clarification: str | None = None
    intent: AnalysisIntent | None = None
    attempts: list[PlanningAttempt] = Field(default_factory=list)
    workflow: ToolWorkflow | None = None
    workflow_review: AgentReview | None = None


class ToolProposal(BaseModel):
    charts: list[ChartSpec] = Field(default_factory=list, max_length=3)
    explanation: str = ""


class ChartChoice(BaseModel):
    """Only presentation choices are model-writable after the intent is established."""

    model_config = {"extra": "forbid"}
    requirement_id: str
    chart_type: Literal["line", "bar", "scatter", "histogram", "box", "heatmap", "pie", "pivot"]
    title: str | None = None
    bar_mode: Literal["group", "stack"] = "group"
    rationale: str = ""


class ToolSelection(BaseModel):
    model_config = {"extra": "forbid"}
    charts: list[ChartChoice] = Field(default_factory=list, max_length=3)
    explanation: str = ""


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
    execution_report: list[ExecutionRecord] = Field(default_factory=list)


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
