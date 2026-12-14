import { displaySourceText, isLegacyPlan, type AnalyticalContract, type Dataset, type Plan } from './api'

const grains: Record<string, string> = { day: '每日', week: '每週', month: '每月', quarter: '每季', year: '每年' }

function ContractContext({ contract, sources }: { contract: AnalyticalContract; sources?: Dataset[] }) {
  const events = 'events' in contract ? contract.events : []
  const measures = 'measures' in contract ? contract.measures : []
  const groupBy = 'group_by' in contract ? contract.group_by : []
  const dateColumn = 'date_column' in contract ? contract.date_column : null
  const dateGrain = 'date_grain' in contract ? contract.date_grain : null
  const transform = 'transform' in contract ? contract.transform : 'none'
  const topN = 'top_n' in contract ? contract.top_n : null
  const binning = 'binning' in contract ? contract.binning : null
  return <div>
    <strong>{contract.question}</strong>
    {!!events.length && <p>事件：{displaySourceText(events.join('、'), sources)}；各事件獨立定義為 1。</p>}
    {!!measures.length && <p>數值條件：{displaySourceText(measures.join('、'), sources)}</p>}
    {!!groupBy.length && <p>分組：{displaySourceText(groupBy.join('、'), sources)}</p>}
    {dateColumn && <p>時間：{displaySourceText(dateColumn, sources)} · {grains[dateGrain || ''] || '原始時間'}</p>}
    {transform === 'growth' && <p>成長率：與上一筆已觀測期間相比；缺少期間不自動補齊，首筆與零分母保留未知。</p>}
    {contract.operation === 'aggregate' && transform === 'share' && <p>占比分母：{contract.share_within.length ? displaySourceText(contract.share_within.join('、'), sources) : '全部已指定母體'}中的同一指標彙總總額。</p>}
    {topN && <p>排名：依已指定指標取前 {topN} 項。</p>}
    {contract.operation === 'event_rate' && <p>分母：每組每個事件的原始有效觀測數；未知事件不視為零。</p>}
    {contract.operation === 'conditional_distribution' && <p>{contract.comparison === 'both' ? '比較事件正例（1）與負例（0）' : '比較各事件正例'}；不同單位使用獨立面板。</p>}
    {binning && <p>區間：{binning.method === 'fixed' ? binning.edges.join('、') : `${binning.bins} 組分位數`}；實際邊界會記錄於結果。</p>}
    {!!contract.population.length && <p>母體限制：{displaySourceText(contract.population.map(f => `${f.column} ${f.op} ${f.value}`).join('、'), sources)}</p>}
    <p>缺值：{contract.missing_policy === 'exclude' ? '依各指標有效觀測計算，不補零' : '有缺值時停止並請求更正定義'}</p>
  </div>
}

export default function PlanContext({ plan }: { plan: Plan }) {
  if (!plan.intent) return null
  const previous = (plan.attempts || []).filter(attempt => attempt.issues.length > 0)
  return <div className="plan-context">
    {isLegacyPlan(plan) && <p className="clarification">這是舊版待確認計畫；開始分析時會依原始需求建立新版 DAG，且不覆寫歷史紀錄。</p>}
    {!!plan.intent.contracts?.length && <details><summary>分析定義與比較方式</summary>
      {plan.intent.contracts.map(contract => <ContractContext key={contract.id} contract={contract} sources={plan.sources}/>)}
    </details>}
    {!plan.intent.contracts?.length && <details open><summary>需求、公式與政策</summary>
      {plan.intent.requirements.map(requirement => <div key={requirement.id}>
        <strong>{requirement.question}</strong>
        {requirement.calculation && <p>計算：{displaySourceText(requirement.calculation, plan.sources)}</p>}
        {requirement.population && <p>母體：{requirement.population}</p>}
        {requirement.time_policy && <p>時間：{requirement.time_policy}</p>}
        {requirement.missing_policy && <p>缺值：{requirement.missing_policy}</p>}
        {!!requirement.sources?.length && <p>來源：{displaySourceText(requirement.sources.join('、'), plan.sources)}</p>}
      </div>)}
    </details>}
    {plan.workflow && <div>
      <strong>計算方式</strong><p>{plan.workflow.explanation}</p>
      <p>每一步執行程式化型別與資料檢查；完成後由 Agent 整體審核結果。修改計畫後需重新確認。</p>
      {plan.workflow_review && <p>計畫檢查：{plan.workflow_review.reason}</p>}
      {plan.workflow.steps.filter(step => step.tool === 'join').map(step => <div className="join-summary" key={step.id}>
        <strong>跨表合併：{step.inputs.map(ref => plan.sources?.find(d => d.source === ref)?.name || ref).join(' → ')}</strong>
        <p>{step.purpose}</p><p>關聯欄位：{displaySourceText(String(step.parameters.on || step.parameters.left_on), plan.sources)} ↔ {displaySourceText(String(step.parameters.on || step.parameters.right_on), plan.sources)} · {step.parameters.how === 'inner' ? '只保留匹配資料' : '保留左表資料'} · {step.parameters.cardinality === 'one_to_one' ? '一對一' : '多對一'}</p>
      </div>)}
      <details><summary>查看工具組合（{plan.workflow.steps.length} 步）</summary>
        {plan.workflow.steps.map(step => <div key={step.id}>
          <p><strong>{step.id}</strong> · {step.tool} ← {displaySourceText(step.inputs.join('、'), plan.sources)}：{step.purpose}</p>
          <pre style={{whiteSpace: 'pre-wrap', overflowWrap: 'anywhere'}}>{displaySourceText(JSON.stringify(step.parameters, null, 2), plan.sources)}</pre>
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
