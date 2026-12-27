from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, TypeAdapter, model_validator


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    missing: int
    unique: int
    sample: list[str]
    role: Literal["measure", "category", "identifier"] | None = None
    description: str = ""
    unit: str = ""
    codes: str = ""


class DatasetProfile(BaseModel):
    id: str
    name: str
    sheet: str | None = None
    version: int = 1
    description: str = ""
    archived: bool = False
    rows: int
    columns: list[ColumnProfile]
    preview: list[dict[str, Any]]


class FilterSpec(BaseModel):
    column: str
    op: Literal["eq", "ne", "gt", "ge", "lt", "le", "contains"] = "eq"
    value: str


class NumericBinning(BaseModel):
    column: str
    method: Literal["fixed", "quantile"] = "quantile"
    bins: int = Field(default=4, ge=2, le=20)
    edges: list[float] = Field(default_factory=list, max_length=21)


class AnalyticalContract(BaseModel):
    """Fields shared by every statistical operation."""

    model_config = {"extra": "forbid"}
    id: str
    question: str
    operation: str
    source: str
    source_quote: str = Field(min_length=1)
    population: list[FilterSpec] = Field(default_factory=list)
    missing_policy: Literal["exclude", "error"] = "exclude"


class AggregateContract(AnalyticalContract):
    operation: Literal["aggregate"]
    group_by: list[str] = Field(default_factory=list, max_length=2)
    group_missing_policy: Literal["exclude", "include"] = "exclude"
    group_missing_quote: str | None = None
    measures: list[str] = Field(default_factory=list, max_length=30)
    aggregation: Literal["count", "sum", "mean", "median", "min", "max", "nunique"] = "mean"
    binning: NumericBinning | None = None
    date_column: str | None = None
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    transform: Literal["none", "share", "growth"] = "none"
    share_within: list[str] = Field(default_factory=list, max_length=2)
    top_n: int | None = Field(default=None, ge=1, le=1_000_000)
    ranking_quote: str | None = None
    presentation: Literal["bar", "line", "pivot"] | None = None
    presentation_quote: str | None = None


class EventRateContract(AnalyticalContract):
    operation: Literal["event_rate"]
    events: list[str] = Field(default_factory=list, max_length=30)
    group_by: list[str] = Field(default_factory=list, max_length=2)
    group_missing_policy: Literal["exclude", "include"] = "exclude"
    group_missing_quote: str | None = None
    denominator: Literal["valid_event_rows", "population_rows"] = "valid_event_rows"
    binning: NumericBinning | None = None
    date_column: str | None = None
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    presentation: Literal["bar", "line", "pivot"] | None = None
    presentation_quote: str | None = None


class DistributionContract(AnalyticalContract):
    operation: Literal["distribution"]
    measures: list[str] = Field(default_factory=list, max_length=30)
    group_by: list[str] = Field(default_factory=list, max_length=2)
    group_missing_policy: Literal["exclude", "include"] = "exclude"
    group_missing_quote: str | None = None
    binning: NumericBinning | None = None
    date_column: str | None = None
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    presentation: Literal["box", "histogram"] | None = None
    presentation_quote: str | None = None


class ConditionalDistributionContract(AnalyticalContract):
    operation: Literal["conditional_distribution"]
    events: list[str] = Field(default_factory=list, max_length=30)
    measures: list[str] = Field(default_factory=list, max_length=30)
    group_by: list[str] = Field(default_factory=list, max_length=2)
    group_missing_policy: Literal["exclude", "include"] = "exclude"
    group_missing_quote: str | None = None
    comparison: Literal["both", "positive"] = "both"
    binning: NumericBinning | None = None
    date_column: str | None = None
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    presentation: Literal["box"] | None = None
    presentation_quote: str | None = None


class RelationshipContract(AnalyticalContract):
    operation: Literal["relationship"]
    measures: list[str] = Field(default_factory=list, max_length=30)
    events: list[str] = Field(default_factory=list, max_length=30)
    group_by: list[str] = Field(default_factory=list, max_length=1)
    group_missing_policy: Literal["exclude", "include"] = "exclude"
    group_missing_quote: str | None = None
    presentation: Literal["scatter"] | None = None
    presentation_quote: str | None = None


class CorrelationContract(AnalyticalContract):
    operation: Literal["correlation"]
    measures: list[str] = Field(default_factory=list, max_length=30)
    events: list[str] = Field(default_factory=list, max_length=30)
    method: Literal["pearson"] = "pearson"
    presentation: Literal["pivot"] | None = None
    presentation_quote: str | None = None


class UnsupportedContract(AnalyticalContract):
    operation: Literal["unsupported"]


CONTRACT_TYPES = (
    AggregateContract,
    EventRateContract,
    DistributionContract,
    ConditionalDistributionContract,
    RelationshipContract,
    CorrelationContract,
    UnsupportedContract,
)


def _discard_legacy_contract_fields(value):
    """Accept stored contracts from the former all-fields model without exposing those fields to LLMs."""
    if not isinstance(value, dict):
        return value
    operation = value.get("operation")
    contract_type = next(
        (model for model in CONTRACT_TYPES if operation in model.model_fields["operation"].annotation.__args__),
        None,
    )
    if contract_type is None:
        return value
    return {key: item for key, item in value.items() if key in contract_type.model_fields}


AnalyticalContractSpec = Annotated[
    AggregateContract | EventRateContract | DistributionContract
    | ConditionalDistributionContract | RelationshipContract | CorrelationContract
    | UnsupportedContract,
    Field(discriminator="operation"),
    BeforeValidator(_discard_legacy_contract_fields),
]
_analytical_contract_adapter = TypeAdapter(AnalyticalContractSpec)


def parse_analytical_contract(value) -> AnalyticalContract:
    return _analytical_contract_adapter.validate_python(value)


class SourceJoin(BaseModel):
    model_config = {"extra": "forbid"}
    id: str
    left: str
    right: str
    left_on: list[str] = Field(min_length=1)
    right_on: list[str] = Field(min_length=1)
    how: Literal["left", "inner"] = "left"
    cardinality: Literal["one_to_one", "many_to_one"] = "many_to_one"
    evidence: str = Field(min_length=1)
    evidence_quote: str | None = None


class ContractDraft(BaseModel):
    model_config = {"extra": "forbid"}
    goal: str
    selection_mode: Literal["all", "representative"] = "all"
    contracts: list[AnalyticalContractSpec] = Field(default_factory=list, max_length=12)
    joins: list[SourceJoin] = Field(default_factory=list, max_length=6)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    clarification: str | None = None


class PresentationChoice(BaseModel):
    model_config = {"extra": "forbid"}
    output_index: int = Field(ge=0, le=11)
    chart_type: Literal["bar", "line", "pivot", "box", "scatter", "histogram"]
    title: str | None = None


class PresentationRevision(BaseModel):
    model_config = {"extra": "forbid"}
    choices: list[PresentationChoice] = Field(min_length=1, max_length=12)


class ContractFinding(BaseModel):
    model_config = {"extra": "forbid"}
    code: Literal["missing_scope", "invented_requirement", "contradictory_definition", "missing_definition"]
    contract_id: str | None = None
    field: str
    request_quote: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=1500)
    needs_user_input: bool = False
    clarification_question: str | None = Field(default=None, max_length=300)


class ContractAssessment(BaseModel):
    model_config = {"extra": "forbid"}
    findings: list[ContractFinding] = Field(default_factory=list, max_length=12)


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
    contracts: list[AnalyticalContractSpec] = Field(default_factory=list)
    joins: list[SourceJoin] = Field(default_factory=list)


class DagRequirement(BaseModel):
    """Business requirement for a DAG; deliberately independent of tool recipes."""

    model_config = {"extra": "forbid"}
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,39}$")
    question: str = Field(min_length=1)
    evidence_quotes: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    required_columns: list[str] = Field(default_factory=list)
    calculation: str = Field(min_length=1)
    population: str = "全部來源資料列"
    time_policy: str | None = None
    missing_policy: str = "排除計算必要欄位的缺值並揭露數量"
    requested_presentation: str | None = None
    output_columns: list[str] = Field(default_factory=list, max_length=30,
                                      description="使用者明確指定的輸出欄名，逐字照抄；未指定時留空")


class DagIntent(BaseModel):
    model_config = {"extra": "forbid"}
    goal: str = Field(min_length=1)
    selection_mode: Literal["all", "representative"] = "all"
    requirements: list[DagRequirement] = Field(min_length=1, max_length=12)
    assumptions: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)


class ClarificationPrompt(BaseModel):
    model_config = {"extra": "forbid"}
    question: str = Field(min_length=1, max_length=300)
    options: list[str] = Field(min_length=2, max_length=4)

    @model_validator(mode="after")
    def unique_options(self):
        self.options = list(dict.fromkeys(option.strip() for option in self.options if option.strip()))
        if len(self.options) < 2:
            raise ValueError("每個釐清問題必須提供 2 至 4 個不同選項")
        return self


# The intent step may refuse only these. Whether anything else is feasible is for planning
# and capability diagnosis to decide, because they see the full tool catalog.
UnsupportedMethod = Literal["預測未來數值", "訓練或套用模型", "分群演算法", "統計檢定"]


class UnsupportedRequest(BaseModel):
    """A request that needs a method the system does not have."""

    model_config = {"extra": "forbid"}
    methods: list[UnsupportedMethod] = Field(min_length=1, max_length=4, description="回答需求必須用到的方法")
    reason: str = Field(min_length=1, max_length=500)
    alternatives: list[str] = Field(default_factory=list, max_length=3,
                                    description="使用者可直接改問、且能用現有資料完成的問題")


class DagIntentResponse(BaseModel):
    model_config = {"extra": "forbid"}
    intent: DagIntent | None = None
    unsupported: UnsupportedRequest | None = None
    clarification: str | None = Field(default=None, max_length=500)
    clarification_options: list[str] = Field(default_factory=list, max_length=4)
    clarification_questions: list[ClarificationPrompt] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def one_answer(self):
        # Some structured-output models populate both generations of the schema.
        # The richer multi-question representation is authoritative.
        if self.clarification_questions:
            self.clarification = None
            self.clarification_options = []
        has_intent = self.intent is not None
        has_clarification = bool(self.clarification and self.clarification.strip()) or bool(self.clarification_questions)
        answers = sum((has_intent, has_clarification, self.unsupported is not None))
        if answers > 1:
            raise ValueError("intent、clarification 與 unsupported 只能提供其中一個，不可同時提供")
        if not answers:
            raise ValueError("intent、clarification 與 unsupported 必須提供其中一個")
        if has_intent and (self.clarification_options or self.clarification_questions):
            raise ValueError("已能定義需求時不可提供釐清選項")
        self.clarification_options = list(dict.fromkeys(
            option.strip() for option in self.clarification_options if option.strip()
        ))
        if self.clarification and not self.clarification_questions and len(self.clarification_options) < 2:
            raise ValueError("需要釐清時必須提供 2 至 4 個可直接回答的選項")
        return self


class PlanningIssue(BaseModel):
    kind: Literal["missing_tool", "data", "invalid_plan", "intent_mismatch", "no_alternative"]
    requirement_id: str | None = None
    message: str
    stage: Literal["intent", "workflow", "presentation", "data"] = "workflow"
    code: str | None = None


class PlanningAttempt(BaseModel):
    number: int
    issues: list[PlanningIssue] = Field(default_factory=list)
    presentation: list[str] = Field(default_factory=list)
    workflow: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None


class ChartSpec(BaseModel):
    requirement_id: str | None = None
    title: str
    chart_type: Literal["line", "bar", "scatter", "histogram", "box", "heatmap", "pie", "pivot", "table"]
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
    tool: Literal["filter", "project", "cast", "derive", "date", "aggregate", "window",
                  "join", "broadcast", "union", "reshape", "sort", "limit", "bin",
                  "distribution", "correlation", "assert",
                  "select", "group_count", "melt",
                  "arithmetic", "fill_null", "date_bucket", "shift", "numeric_bucket",
                  "drop_null", "rename", "check_data"]
    inputs: list[str] = Field(min_length=1, max_length=2)
    parameters: dict[str, Any]
    purpose: str = Field(min_length=1)


class WorkflowChart(BaseModel):
    model_config = {"extra": "forbid"}
    source: str
    requirement_ids: list[str] = Field(min_length=1)
    title: str
    chart_type: Literal["bar", "line", "scatter", "histogram", "box", "pie", "pivot", "table"]
    x: str
    y: str | None = None
    series: str | None = None
    percent: bool = False
    facet: str | None = None
    independent_axes: bool = False


class ToolWorkflow(BaseModel):
    model_config = {"extra": "forbid"}
    workflow_version: Literal[1, 2] = 1
    steps: list[ToolStep] = Field(min_length=1, max_length=48)
    outputs: list[WorkflowChart] = Field(min_length=1, max_length=12)
    explanation: str = Field(min_length=1)


class RowCondition(BaseModel):
    model_config = {"extra": "forbid"}
    column: str
    op: Literal["eq", "ne", "gt", "ge", "lt", "le", "is_null", "not_null", "is_blank"]
    value: str | None = Field(default=None, description=(
        "比較值；is_null、not_null、is_blank 不填。is_null 是缺值，is_blank 只指空字串"))


class DataConcern(BaseModel):
    """A state of the source data that would make a plan wrong, for code to look up."""

    model_config = {"extra": "forbid"}
    source: str = Field(description="來源識別碼，與 workflow 步驟 inputs 使用的相同；不可填步驟 id")
    kind: Literal["rows_match", "group_without_match", "period_gap", "duplicate"] = Field(description=(
        "rows_match：存在同時符合全部 conditions 的列，『或』的關係要分成多項；"
        "group_without_match：按 by 分組後，有某組沒有任何一列符合全部 conditions；"
        "period_gap：column 的期間在 by 各組內不連續，各門市或公司分開計算時 by 必須填該欄；duplicate：by 欄位的組合有重複"))
    by: list[str] = Field(default_factory=list, max_length=5)
    conditions: list[RowCondition] = Field(default_factory=list, max_length=5)
    column: str | None = Field(default=None, description="只用於 period_gap")
    grain: Literal["day", "week", "month", "quarter", "year"] | None = Field(
        default=None, description="只用於 period_gap")


class AgentReview(BaseModel):
    model_config = {"extra": "forbid"}
    approved: bool
    reason: str = Field(min_length=1)
    target: Literal["intent", "workflow", "presentation", "clarification"] = "workflow"
    requirement_id: str | None = None
    clarification_question: str | None = Field(default=None, max_length=300)
    clarification_options: list[str] = Field(default_factory=list, max_length=4)
    clarification_questions: list[ClarificationPrompt] = Field(default_factory=list, max_length=4)
    data_concerns: list[DataConcern] = Field(default_factory=list, max_length=5, description=(
        "只在計畫審核退回時填寫：理由中取決於來源資料是否有某種狀況的疑慮；沒有就留空"))
    other_problem: str | None = Field(default=None, max_length=500, description=(
        "只在計畫審核退回時填寫：理由中與資料狀況無關、不論資料如何都存在的問題；沒有就填 null"))

    @model_validator(mode="after")
    def valid_clarification_choices(self):
        if self.clarification_questions:
            self.clarification_question = None
            self.clarification_options = []
        self.clarification_options = list(dict.fromkeys(
            option.strip() for option in self.clarification_options if option.strip()
        ))
        if (self.target == "clarification" and self.clarification_question
                and not self.clarification_questions and len(self.clarification_options) < 2):
            raise ValueError("需要使用者釐清時必須提供 2 至 4 個選項")
        return self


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
    sources: list[dict[str, Any]] = Field(default_factory=list)
    dataset_versions: dict[str, int] = Field(default_factory=dict)
    steps: list[str]
    charts: list[ChartSpec] = Field(min_length=1, max_length=12)
    clarification: str | None = None
    intent: AnalysisIntent | DagIntent | None = None
    attempts: list[PlanningAttempt] = Field(default_factory=list)
    workflow: ToolWorkflow | None = None
    workflow_review: AgentReview | None = None
    compiler_version: int = 0
    table_schemas: dict[str, Any] = Field(default_factory=dict)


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


class ColumnMetadata(BaseModel):
    name: str
    description: str = Field(default="", max_length=2000)
    unit: str = Field(default="", max_length=200)
    codes: str = Field(default="", max_length=4000)


class DatasetMetadata(BaseModel):
    description: str = Field(default="", max_length=4000)
    columns: list[ColumnMetadata] = Field(default_factory=list)


class MetadataRequest(DatasetMetadata):
    version: int = Field(ge=1)


class SessionRequest(BaseModel):
    dataset_ids: list[str] = Field(default_factory=list)
