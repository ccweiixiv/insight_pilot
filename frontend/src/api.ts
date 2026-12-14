export type ColumnMetadata = { name: string; description: string; unit: string; codes: string }
export type Metadata = { description: string; columns: ColumnMetadata[] }
export type Column = ColumnMetadata & { name: string; dtype: 'number' | 'date' | 'text'; role: 'measure' | 'category' | 'identifier'; missing: number; unique: number; sample: string[] }
export type Dataset = { id: string; name: string; version: number; description: string; archived: boolean; source?: string; sheet: string | null; rows: number; columns: Column[]; preview: Record<string, unknown>[] }
export type ChartSpec = { title: string; chart_type: string; x: string | null; y: string | null; series: string | null; columns: string[] | null; reshape: 'none' | 'binary_indicators'; bar_mode: 'group' | 'stack'; aggregation: string; transform: string; rate_filter: {column: string; op: string; value: string} | null; date_grain: string | null; top_n: number | null; filters: {column: string; op: string; value: string}[]; rationale: string }
type ContractBase = { id: string; question: string; source: string; source_quote: string; missing_policy: 'exclude' | 'error'; population: {column: string; op: string; value: string}[] }
type Presentation = { presentation?: string | null; presentation_quote?: string | null }
type TimeFields = { date_column: string | null; date_grain: string | null }
type GroupFields = { group_by: string[]; binning: {column: string; method: string; bins: number; edges: number[]} | null }
export type AnalyticalContract = ContractBase & (
  | ({ operation: 'aggregate'; measures: string[]; aggregation: string; transform: string; share_within: string[]; top_n: number | null; ranking_quote: string | null } & GroupFields & TimeFields & Presentation)
  | ({ operation: 'event_rate'; events: string[]; denominator: string } & GroupFields & TimeFields & Presentation)
  | ({ operation: 'distribution'; measures: string[] } & GroupFields & TimeFields & Presentation)
  | ({ operation: 'conditional_distribution'; events: string[]; measures: string[]; comparison: 'both' | 'positive' } & GroupFields & TimeFields & Presentation)
  | ({ operation: 'relationship'; events: string[]; measures: string[]; group_by: string[] } & Presentation)
  | ({ operation: 'correlation'; events: string[]; measures: string[]; method: 'pearson' } & Presentation)
  | { operation: 'unsupported' }
)
export type AnalysisIntent = { goal: string; selection_mode?: 'all' | 'representative'; requirements: { id: string; question: string; sources?: string[]; required_columns?: string[]; calculation?: string; population?: string; time_policy?: string | null; missing_policy?: string; requested_presentation?: string | null }[]; assumptions: string[]; data_limitations: string[]; contracts?: AnalyticalContract[] }
export type PlanningAttempt = { number: number; issues: {kind: string; requirement_id: string | null; message: string}[]; presentation: string[] }
export type Workflow = { workflow_version?: 1 | 2; steps: {id: string; tool: string; inputs: string[]; parameters: Record<string, unknown>; purpose: string}[]; outputs: {source: string; title: string; requirement_ids: string[]}[]; explanation: string }
export type Review = { approved: boolean; reason: string }
export type ExecutionRecord = {step_id: string; tool: string; status: 'running' | 'reviewing' | 'completed' | 'failed'; summary: {rows?: number}; review?: Review | null; error?: string | null}
export type Plan = { sources?: Dataset[]; dataset_versions?: Record<string, number>; goal: string; steps: string[]; charts: ChartSpec[]; clarification: string | null; intent?: AnalysisIntent | null; attempts?: PlanningAttempt[]; workflow?: Workflow | null; workflow_review?: Review | null; compiler_version?: number }
// Demo plans (compiler_version -1) run without a DAG; any other non-v2 plan predates the DAG workflow.
export const isLegacyPlan = (plan: Plan) => plan.compiler_version !== -1 && plan.workflow?.workflow_version !== 2
export type Chart = { id: string; title: string; figure: { data: unknown[]; layout: object }; table: Record<string, unknown>[]; summary: Record<string, unknown> }
export type Result = { answer: string; plan: Plan; charts: Chart[]; limitations: string[] }
export type ClarificationQuestion = { question: string; options: string[] }
export type Run = { sources?: Dataset[]; id: string; session_id: string; prompt: string; display_prompt: string; root_prompt: string; revisions: string[]; status: string; plan: Plan | null; result: Result | null; error: string | null; clarification_options?: string[]; clarification_questions?: ClarificationQuestion[]; execution_report?: ExecutionRecord[] | null }
export type Session = { id: string; dataset_id: string; dataset_ids: string[]; datasets: Dataset[]; runs: Run[] }
export type SessionSummary = { id: string; title: string; dataset_ids: string[]; created_at: string }
export type TraceEvent = { id: number; run_id: string; parent_id: number | null; stage: string; status: string; created_at: string; elapsed_ms: number | null; payload: Record<string, unknown> }
export type TracePage = { items: TraceEvent[]; next_after_id: number; has_more: boolean }

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options)
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(typeof data.detail === "string" ? data.detail : `請檢查輸入內容（HTTP ${response.status}）`)
  }
  return response.json() as Promise<T>
}

export const json = (value: object): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(value) })

export function displaySourceText(text: string, sources: Dataset[] = []): string {
  // Qualified columns (`handle::column`) first, then bare handles such as a requirement's source list.
  return sources.reduce((value, source) => {
    if (!source.source) return value
    const name = `${source.name}${source.sheet ? `（${source.sheet}）` : ''}`
    return value.split(`${source.source}::`).join(`${name} · `).split(source.source).join(name)
  }, text)
}
