import { displaySourceText, type Plan } from './api'

const grains: Record<string, string> = { day: '每日', week: '每週', month: '每月', quarter: '每季', year: '每年' }

export default function PlanContext({ plan }: { plan: Plan }) {
  if (!plan.intent) return null
  const previous = (plan.attempts || []).filter(attempt => attempt.issues.length > 0)
  return <div className="plan-context">
    {!!plan.intent.contracts?.length && <details><summary>分析定義與比較方式</summary>
      {plan.intent.contracts.map(contract => <div key={contract.id}>
        <strong>{contract.question}</strong>
        {!!contract.events.length && <p>事件：{displaySourceText(contract.events.join('、'), plan.sources)}；各事件獨立定義為 1。</p>}
        {!!contract.measures.length && <p>數值條件：{displaySourceText(contract.measures.join('、'), plan.sources)}</p>}
        {!!contract.group_by.length && <p>分組：{displaySourceText(contract.group_by.join('、'), plan.sources)}</p>}
        {contract.date_column && <p>時間：{displaySourceText(contract.date_column, plan.sources)} · {grains[contract.date_grain || ''] || '原始時間'}</p>}
        {contract.transform === 'growth' && <p>成長率：與上一筆已觀測期間相比；缺少期間不自動補齊，首筆與零分母保留未知。</p>}
        {contract.transform === 'share' && <p>占比分母：{contract.share_within?.length ? displaySourceText(contract.share_within.join('、'), plan.sources) : '全部已指定母體'}中的同一指標彙總總額。</p>}
        {contract.top_n && <p>排名：依已指定指標取前 {contract.top_n} 項。</p>}
        {contract.operation === 'event_rate' && <p>分母：每組每個事件的原始有效觀測數；未知事件不視為零。</p>}
        {contract.operation === 'conditional_distribution' && <p>{contract.comparison === 'both' ? '比較事件正例（1）與負例（0）' : '比較各事件正例'}；不同單位使用獨立面板。</p>}
        {contract.binning && <p>區間：{contract.binning.method === 'fixed' ? contract.binning.edges.join('、') : `${contract.binning.bins} 組分位數`}；實際邊界會記錄於結果。</p>}
        {!!contract.population.length && <p>母體限制：{displaySourceText(contract.population.map(f => `${f.column} ${f.op} ${f.value}`).join('、'), plan.sources)}</p>}
        <p>缺值：{contract.missing_policy === 'exclude' ? '依各指標有效觀測計算，不補零' : '有缺值時停止並請求更正定義'}</p>
      </div>)}
    </details>}
    {plan.workflow && <div>
      <strong>計算方式</strong><p>{plan.workflow.explanation}</p>
      <p>每一步完成後由 Agent 檢查結果摘要；若未通過會停止，修改計畫後需重新確認。</p>
      {plan.workflow_review && <p>計畫檢查：{plan.workflow_review.reason}</p>}
      {plan.workflow.steps.filter(step => step.tool === 'join').map(step => <div className="join-summary" key={step.id}>
        <strong>跨表合併：{step.inputs.map(ref => plan.sources?.find(d => d.source === ref)?.name || ref).join(' → ')}</strong>
        <p>{step.purpose}</p><p>關聯欄位：{displaySourceText(String(step.parameters.on || step.parameters.left_on), plan.sources)} ↔ {displaySourceText(String(step.parameters.on || step.parameters.right_on), plan.sources)} · {step.parameters.how === 'inner' ? '只保留匹配資料' : '保留左表資料'} · {step.parameters.cardinality === 'one_to_one' ? '一對一' : '多對一'}</p>
      </div>)}
      <details><summary>查看工具組合（{plan.workflow.steps.length} 步）</summary>
        {plan.workflow.steps.map(step => <div key={step.id}>
          <p><strong>{step.id}</strong> · {step.tool} ← {step.inputs.join('、')}：{step.purpose}</p>
          <pre style={{whiteSpace: 'pre-wrap', overflowWrap: 'anywhere'}}>{JSON.stringify(step.parameters, null, 2)}</pre>
        </div>)}
      </details>
    </div>}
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
