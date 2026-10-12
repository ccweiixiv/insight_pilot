export type Column = { name: string; dtype: 'number' | 'date' | 'text'; role: 'measure' | 'category' | 'identifier'; missing: number; unique: number; sample: string[] }
export type Dataset = { id: string; name: string; sheet: string | null; rows: number; columns: Column[]; preview: Record<string, unknown>[] }
export type ChartSpec = { title: string; chart_type: string; x: string | null; y: string | null; series: string | null; columns: string[] | null; reshape: 'none' | 'binary_indicators'; bar_mode: 'group' | 'stack'; aggregation: string; transform: string; rate_filter: {column: string; op: string; value: string} | null; date_grain: string | null; top_n: number | null; filters: {column: string; op: string; value: string}[]; rationale: string }
export type AnalysisIntent = { goal: string; selection_mode?: 'all' | 'representative'; requirements: { id: string; question: string }[]; assumptions: string[]; data_limitations: string[] }
export type PlanningAttempt = { number: number; issues: {kind: string; requirement_id: string | null; message: string}[]; presentation: string[] }
export type Workflow = { steps: {id: string; tool: string; inputs: string[]; parameters: Record<string, unknown>; purpose: string}[]; outputs: {source: string; title: string; requirement_ids: string[]}[]; explanation: string }
export type Review = { approved: boolean; reason: string }
export type ExecutionRecord = {step_id: string; tool: string; status: 'running' | 'reviewing' | 'completed' | 'failed'; summary: {rows?: number}; review?: Review | null; error?: string | null}
export type Plan = { goal: string; steps: string[]; charts: ChartSpec[]; clarification: string | null; intent?: AnalysisIntent | null; attempts?: PlanningAttempt[]; workflow?: Workflow | null; workflow_review?: Review | null }
export type Chart = { id: string; title: string; figure: { data: unknown[]; layout: object }; table: Record<string, unknown>[]; summary: Record<string, unknown> }
export type Result = { answer: string; plan: Plan; charts: Chart[]; limitations: string[] }
export type Run = { id: string; session_id: string; prompt: string; display_prompt: string; root_prompt: string; revisions: string[]; status: string; plan: Plan | null; result: Result | null; error: string | null; execution_report?: ExecutionRecord[] | null }
export type Session = { id: string; dataset_id: string; runs: Run[] }

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options)
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(data.detail || `HTTP ${response.status}`)
  }
  return response.json() as Promise<T>
}

export const json = (value: object): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(value) })
