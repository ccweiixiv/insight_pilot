import { useEffect, useState } from 'react'
import { api, type TraceEvent, type TracePage } from './api'

const stages: Record<string, string> = {
  planning: '規劃流程', execution: '執行流程', llm_contract_intent: '理解分析需求',
  contract_validation: '檢查分析定義', llm_contract_review: '審核分析需求',
  compile_contracts: '產生計算計畫', llm_workflow_review: '審核計畫與結果', review_data_check: '以來源資料查核審核疑慮',
  routing: '流程決策', confirmation: '使用者確認', model_response: '模型回應',
  llm_explain: '產生分析說明',
  llm_presentation_repair: '調整呈現方式', presentation_repair: '呈現調整結果',
  llm_dag_intent: '理解分析需求', llm_dag_workflow: '組合分析 DAG', llm_capability_diagnosis: '工具能力診斷',
}
const statuses: Record<string, string> = { started: '開始', completed: '完成', failed: '失敗',
  retry: '重新規劃', intent_retry: '修正需求結構', review_retry: '重新檢查審核意見', stopped: '停止', received: '已收到', approved: '已確認', cancelled: '已取消',
  awaiting_confirmation: '等待確認', needs_clarification: '需要補充' }

export default function RunTrace({ runId, status }: { runId: string; status: string }) {
  const [open, setOpen] = useState(false)
  const [items, setItems] = useState<TraceEvent[]>([])
  const [after, setAfter] = useState(0)
  const [hasMore, setHasMore] = useState(false)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    let active = true
    async function refresh() {
      setLoading(true)
      try {
        const page = await api<TracePage>(`/runs/${runId}/trace?after_id=${after}&limit=100`, { signal: controller.signal })
        if (!active) return
        setItems(previous => [...previous, ...page.items.filter(item => !previous.some(old => old.id === item.id))])
        setHasMore(page.has_more)
        setError('')
      } catch (reason) {
        if (active) setError(reason instanceof Error ? reason.message : '無法載入紀錄')
      } finally { if (active) setLoading(false) }
    }
    void refresh()
    const timer = ['planning', 'running'].includes(status) ? window.setInterval(() => { void refresh() }, 2000) : undefined
    return () => { active = false; controller.abort(); window.clearInterval(timer) }
  }, [open, runId, status, after])
  return <details className="run-trace" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Agent 流程紀錄{items.length > 0 ? `（已載入 ${items.length} 筆）` : ''}</summary>
    {error && <p role="alert">{error}</p>}
    {open && items.length === 0 && <p>{loading ? '正在載入…' : '這筆歷史分析沒有流程事件紀錄。'}</p>}
    <ol>{items.map(item => <li key={item.id} className={item.status === 'failed' ? 'trace-failed' : ''}>
      <span>{new Date(item.created_at).toLocaleString('zh-TW')}</span>{' '}
      <strong>{stages[item.stage] || (item.stage.startsWith('tool:') ? `計算：${item.stage.slice(5)}` : item.stage)}</strong>
      {' · '}{statuses[item.status] || item.status}{item.elapsed_ms != null ? ` · ${item.elapsed_ms} ms` : ''}
      <details><summary>查看輸入、輸出與依據</summary><pre>{JSON.stringify(item.payload, null, 2)}</pre></details>
    </li>)}</ol>
    {hasMore && <button className="ghost-button" disabled={loading} onClick={() => setAfter(items.at(-1)?.id || 0)}>載入後續紀錄</button>}
  </details>
}
