import type { ExecutionRecord } from './api'

const labels = {running: '計算中', reviewing: 'Agent 整體檢查中', completed: '程式檢查完成', failed: '已停止'}

export default function ExecutionProgress({ records }: {records?: ExecutionRecord[] | null}) {
  if (!records?.length) return null
  return <details className="plan-context" open>
    <summary>計算與檢查紀錄</summary>
    {records.map(record => <div key={record.step_id}>
      <p><strong>{record.tool === 'final_review' ? '最終結果檢查' : record.step_id} · {record.tool === 'final_review' && record.status === 'completed' ? 'Agent 已確認' : labels[record.status]}</strong>
        {record.summary.rows !== undefined && ` · ${record.summary.rows} 列結果`}</p>
      {record.review && <p>{record.review.reason}</p>}
      {record.error && <p className="error-card">{record.error}</p>}
    </div>)}
  </details>
}
