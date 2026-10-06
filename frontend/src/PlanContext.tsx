import type { Plan } from './api'

export default function PlanContext({ plan }: { plan: Plan }) {
  if (!plan.intent) return null
  const previous = (plan.attempts || []).filter(attempt => attempt.issues.length > 0)
  return <div className="plan-context">
    {plan.intent.assumptions.length > 0 && <div><strong>分析假設</strong>
      {plan.intent.assumptions.map((item, index) => <p key={index}>{item}</p>)}
    </div>}
    {plan.intent.data_limitations.length > 0 && <div><strong>資料限制</strong>
      {plan.intent.data_limitations.map((item, index) => <p key={index}>{item}</p>)}
    </div>}
    {previous.length > 0 && <details>
      <summary>已找到保留原始需求的備案（第 {plan.attempts?.length} 輪）</summary>
      {previous.map(attempt => <p key={attempt.number}>
        第 {attempt.number} 輪：{attempt.issues.map(issue => issue.message).join('；')}
      </p>)}
    </details>}
    <strong>要回答的問題</strong>
  </div>
}
