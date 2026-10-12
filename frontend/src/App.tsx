import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { Activity, ArrowRight, BarChart3, Check, ChevronDown, CircleHelp, Database, Download, FileSpreadsheet, FileText, Menu, Plus, Send, Sparkles, Trash2, UploadCloud, X } from 'lucide-react'
import PlanContext from './PlanContext'
import ExecutionProgress from './ExecutionProgress'
import { api, json, type ChartSpec, type Dataset, type Run, type Session } from './api'

const examples = ['比較每月趨勢，找出最高點', '各類別的數值排名前十', '這份資料有哪些值得注意的分布？']
const ChartPlot = lazy(() => import('./ChartPlot'))
const statusText: Record<string, string> = { planning: '正在理解需求並檢查可行方案…', awaiting_confirmation: '等待確認計畫', running: '正在計算與繪圖…', completed: '分析完成', failed: '分析失敗', cancelled: '已取消', superseded: '已更新計畫' }

function chartDescription(chart: ChartSpec): string {
  if (chart.reshape === 'binary_indicators')
    return `${chart.x} × ${(chart.columns || []).join(' / ')} → 發生件數`
  if (chart.chart_type === 'heatmap')
    return `${chart.columns?.join('、') || '非識別碼的數值欄位'} → Pearson 相關係數`
  const measure = chart.y || '筆數'
  if (chart.chart_type === 'pivot')
    return `${chart.x} × ${chart.series} → ${measure} · ${chart.aggregation}`
  const split = chart.series ? ` · 依 ${chart.series} 分組${chart.chart_type === 'bar' && chart.bar_mode === 'stack' ? '（堆疊）' : ''}` : ''
  return `${chart.x} → ${measure} · ${chart.aggregation}${split}${chart.transform !== 'none' ? ` · ${chart.transform}` : ''}${chart.date_grain ? ` · ${chart.date_grain}` : ''}${chart.top_n ? ` · 前 ${chart.top_n} 名` : ''}`
}

function App() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [selected, setSelected] = useState<Dataset | null>(null)
  const [session, setSession] = useState<Session | null>(null)
  const [prompt, setPrompt] = useState('')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [uploadOpen, setUploadOpen] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [reviseId, setReviseId] = useState<string | null>(null)
  const [revision, setRevision] = useState('')
  const [tab, setTab] = useState<'overview' | 'data'>('overview')
  const [demoMode, setDemoMode] = useState<boolean | null>(null)
  const [llmConfigured, setLlmConfigured] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)
  const watchedRuns = useRef(new Set<string>())

  async function refreshDatasets() {
    const all = await api<Dataset[]>('/datasets')
    setDatasets(all)
    const lastId = localStorage.getItem('insight-dataset')
    const found = all.find(d => d.id === lastId) || all[0]
    if (found) setSelected(found)
  }

  useEffect(() => {
    refreshDatasets().catch(e => setMessage(e.message))
    let mounted = true
    async function refreshMode() {
      try {
        const data = await api<{demo_mode: boolean; llm_configured: boolean}>('/health', { cache: 'no-store' })
        if (mounted) {
          setDemoMode(data.demo_mode)
          setLlmConfigured(data.llm_configured)
        }
      } catch { /* Retain the last known mode while the backend restarts. */ }
    }
    refreshMode()
    const timer = window.setInterval(refreshMode, 5000)
    window.addEventListener('focus', refreshMode)
    return () => { mounted = false; window.clearInterval(timer); window.removeEventListener('focus', refreshMode) }
  }, [])
  useEffect(() => {
    if (!selected) return
    localStorage.setItem('insight-dataset', selected.id)
    const sessionId = localStorage.getItem(`insight-session-${selected.id}`)
    if (sessionId) {
      api<Session>(`/sessions/${sessionId}`).then(data => {
        setSession(data)
        data.runs.filter(r => ['planning', 'running'].includes(r.status)).forEach(r => watch(r.id, data.id))
      }).catch(() => setSession(null))
    } else setSession(null)
  }, [selected?.id])
  useEffect(() => {
    if (!session?.runs.some(run => run.status === 'awaiting_confirmation')) return
    const sessionId = session.id
    async function refreshPendingPlan() {
      try {
        const updated = await api<Session>(`/sessions/${sessionId}`, { cache: 'no-store' })
        setSession(current => current?.id === sessionId ? updated : current)
      } catch { /* Keep the visible plan if the backend is restarting. */ }
    }
    window.addEventListener('focus', refreshPendingPlan)
    const timer = window.setInterval(refreshPendingPlan, 10_000)
    return () => { window.removeEventListener('focus', refreshPendingPlan); window.clearInterval(timer) }
  }, [session?.id, session?.runs.at(-1)?.status])
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [session?.runs.length, session?.runs.at(-1)?.status])

  async function ensureSession() {
    if (!selected) throw new Error('請先選擇資料集')
    if (session?.dataset_id === selected.id) return session.id
    const created = await api<{ id: string }>('/sessions?dataset_id=' + selected.id, { method: 'POST' })
    localStorage.setItem(`insight-session-${selected.id}`, created.id)
    setSession({ id: created.id, dataset_id: selected.id, runs: [] })
    return created.id
  }

  function watch(runId: string, sessionId: string) {
    if (watchedRuns.current.has(runId)) return
    watchedRuns.current.add(runId)
    const source = new EventSource(`/api/runs/${runId}/events`)
    source.addEventListener('run', async (event) => {
      const run = JSON.parse((event as MessageEvent).data) as Run
      setSession(current => current && current.id === sessionId
        ? { ...current, runs: current.runs.some(r => r.id === run.id) ? current.runs.map(r => r.id === run.id ? run : r) : [...current.runs, run] }
        : current)
      if (['awaiting_confirmation', 'completed', 'failed', 'cancelled', 'superseded'].includes(run.status)) {
        source.close()
        watchedRuns.current.delete(runId)
        setBusy(false)
      }
    })
    source.onerror = () => { source.close(); watchedRuns.current.delete(runId); setBusy(false); setMessage('連線中斷，請重新整理查看分析狀態') }
  }

  async function submit(text = prompt) {
    if (!text.trim() || !selected || busy) return
    setMessage(''); setBusy(true)
    try {
      const mode = await api<{demo_mode: boolean; llm_configured: boolean}>('/health', { cache: 'no-store' })
      setDemoMode(mode.demo_mode)
      setLlmConfigured(mode.llm_configured)
      if (!mode.demo_mode && !mode.llm_configured) {
        setMessage('請在 .env 設定 OPENAI_API_KEY，然後重新啟動後端')
        setBusy(false)
        return
      }
      setPrompt('')
      const sessionId = await ensureSession()
      const run = await api<Run>('/runs', json({ session_id: sessionId, text: text.trim() }))
      setSession(current => current ? { ...current, runs: [...current.runs, run] } : current)
      watch(run.id, sessionId)
    } catch (e) { setBusy(false); setMessage((e as Error).message) }
  }

  async function confirm(runId: string, approved: boolean) {
    setBusy(true); setMessage('')
    try {
      const run = await api<Run>(`/runs/${runId}/confirm`, json({ approved }))
      setSession(current => current ? { ...current, runs: current.runs.map(r => r.id === run.id ? run : r) } : current)
      if (approved && session) watch(runId, session.id)
      else setBusy(false)
    } catch (e) { setBusy(false); setMessage((e as Error).message) }
  }

  async function revise(runId: string) {
    if (!revision.trim()) return
    setBusy(true); setMessage('')
    try {
      const run = await api<Run>(`/runs/${runId}/revise`, json({ instructions: revision.trim() }))
      setSession(current => current ? { ...current, runs: [...current.runs.map(r => r.id === runId ? { ...r, status: 'superseded' } : r), run] } : current)
      setRevision(''); setReviseId(null)
      if (session) watch(run.id, session.id)
    } catch (e) { setBusy(false); setMessage((e as Error).message) }
  }

  async function onUploaded(dataset: Dataset) {
    setDatasets(current => [dataset, ...current])
    setSelected(dataset)
    setUploadOpen(false)
    setTab('overview')
    setMessage('資料已匯入，可以開始提問')
  }

  async function removeSelected() {
    if (!selected || !window.confirm(`刪除「${selected.name}」與相關對話？`)) return
    await api(`/datasets/${selected.id}`, { method: 'DELETE' })
    localStorage.removeItem(`insight-session-${selected.id}`)
    const remaining = datasets.filter(d => d.id !== selected.id)
    setDatasets(remaining); setSelected(remaining[0] || null); setSession(null)
  }

  const active = session?.runs.some(r => ['planning', 'running'].includes(r.status)) || session?.runs.some(r => r.status === 'awaiting_confirmation')

  return <div className="app-shell">
    <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
      <div className="brand"><span className="brand-icon"><Activity size={22}/></span><span>Insight<span className="brand-accent">Pilot</span><small>AI 數據分析工作台</small></span><button className="mobile-close" onClick={() => setSidebarOpen(false)}><X size={18}/></button></div>
      <button className="new-data" onClick={() => setUploadOpen(true)}><Plus size={17}/> 匯入新資料 <ArrowRight size={16}/></button>
      <div className="side-label">你的資料集 <span>{datasets.length}</span></div>
      <div className="dataset-list">{datasets.map(d => <button key={d.id} className={`dataset-item ${selected?.id === d.id ? 'selected' : ''}`} onClick={() => { setSelected(d); setSidebarOpen(false) }}><FileSpreadsheet size={19}/><span><strong>{d.name}</strong><small>{d.rows.toLocaleString()} 筆 · {d.columns.length} 欄{d.sheet ? ` · ${d.sheet}` : ''}</small></span></button>)}</div>
      <div className="side-bottom"><div className="side-tip"><Sparkles size={17}/><span>用日常語言提問，讓分析自然發生。</span></div><div className="side-mode"><span className="mode-dot"/> {demoMode === null ? '檢查設定中' : demoMode ? '示範模式' : llmConfigured ? '真實 Agent 模式' : '缺少模型金鑰'}</div></div>
    </aside>

    <main className="main">
      <header className="topbar"><button className="menu-button" onClick={() => setSidebarOpen(true)}><Menu size={20}/></button><div className="breadcrumb">工作台 <span>/</span> <strong>{selected?.name || '開始使用'}</strong></div><div className="top-actions"><span className="live-badge"><span/> {demoMode === null ? '檢查設定中' : demoMode ? '示範模式' : llmConfigured ? 'AI 分析就緒' : '缺少模型金鑰'}</span><button className="help-button" title="使用說明" onClick={() => setMessage('先上傳 CSV 或 Excel，再描述想從資料中看到什麼；確認計畫後會產生圖表。')}><CircleHelp size={19}/></button></div></header>
      {selected ? <>
        <section className="dataset-hero"><div><div className="eyebrow">DATA WORKSPACE <span className="eyebrow-line"/></div><h1>{selected.name}</h1><p>探索資料、提出問題，讓 AI 幫你找到重要的訊號。</p><div className="hero-stats"><span><Database size={15}/>{selected.rows.toLocaleString()} 筆資料</span><span><BarChart3 size={15}/>{selected.columns.length} 個欄位</span><span><Check size={15}/>已準備就緒</span></div></div><div className="hero-art"><div className="art-grid"/><div className="art-bars"><i/><i/><i/><i/><i/><i/><i/></div><div className="art-curve"/></div></section>
        <nav className="tabs"><button className={tab === 'overview' ? 'active' : ''} onClick={() => setTab('overview')}><Sparkles size={16}/> 智慧分析</button><button className={tab === 'data' ? 'active' : ''} onClick={() => setTab('data')}><Database size={16}/> 資料預覽</button><div className="tab-spacer"/><button className="delete-button" onClick={removeSelected}><Trash2 size={15}/> 刪除資料</button></nav>
        {tab === 'data' ? <DataPreview dataset={selected} onChange={updated => { setSelected(updated); setDatasets(all => all.map(d => d.id === updated.id ? updated : d)) }} /> : <div className="workspace"><div className="conversation">{demoMode === false && !llmConfigured && <div className="error-card config-warning">真實 Agent 尚未設定：請在 .env 填入 OPENAI_API_KEY，然後重新啟動後端。</div>}
          {(!session || session.runs.length === 0) && <div className="empty-chat"><div className="empty-icon"><Sparkles size={27}/></div><h2>你想從資料中發現什麼？</h2><p>描述你關心的問題，AI 會先規劃分析方式與圖表，待你確認後再開始。</p><div className="suggestions">{examples.map(x => <button key={x} onClick={() => setPrompt(x)}><Sparkles size={14}/>{x}<ArrowRight size={14}/></button>)}</div></div>}
          {session?.runs.map(run => <div className="run-block" key={run.id}><div className="user-message"><div className="avatar user-avatar">你</div><div className="bubble">{run.display_prompt || run.prompt}</div></div><div className="agent-message"><div className="avatar agent-avatar"><Sparkles size={17}/></div><div className="agent-content"><div className="agent-name">Insight Pilot <span>· {statusText[run.status]}</span></div>{run.status === 'planning' || run.status === 'running' ? <div className="loading-card"><span className="spinner"/>{statusText[run.status]}</div> : null}<ExecutionProgress records={run.execution_report}/>{run.error && <div className="error-card">{run.error}</div>}{run.plan && run.status === 'awaiting_confirmation' && <div className="plan-card"><div className="plan-heading"><span className="plan-icon"><FileText size={17}/></span><div><strong>分析計畫</strong><small>可修改計畫，或直接開始分析</small></div><span className="plan-count">{run.plan.charts.length} 張圖表</span></div><p className="plan-goal">{run.plan.goal}</p>{run.plan.clarification && <p className="clarification">可補充：{run.plan.clarification}</p>}<PlanContext plan={run.plan}/><div className="plan-steps">{run.plan.steps.map((step, index) => <div key={index}><span>{String(index + 1).padStart(2, '0')}</span>{step}</div>)}</div><div className="plan-chart-list"><strong className="plan-presentation-label">呈現方式</strong>{run.plan.charts.map((c, i) => <div className="plan-chart" key={i}><div><BarChart3 size={15}/><strong>{c.title}</strong><span>{c.chart_type}</span></div><p>{chartDescription(c)}</p>{c.rate_filter && <small>比例分子：{c.rate_filter.column} {c.rate_filter.op} {c.rate_filter.value}；分母：每個 {c.x} 群組總筆數</small>}{c.filters.length > 0 && <small>篩選：{c.filters.map(f => `${f.column} ${f.op} ${f.value}`).join('、')}</small>}{c.rationale && <small>{c.rationale}</small>}</div>)}</div>{reviseId === run.id ? <div className="revision-box"><textarea value={revision} onChange={e => setRevision(e.target.value)} placeholder="例如：改成平均值，只看前 10 名"/><div><button className="ghost-button" onClick={() => setReviseId(null)}>返回</button><button className="primary-button" disabled={busy || !revision.trim()} onClick={() => revise(run.id)}>送出修改 <ArrowRight size={15}/></button></div></div> : <div className="plan-actions"><button className="ghost-button" disabled={busy} onClick={() => { setReviseId(run.id); setRevision('') }}>修改計畫</button><button className="ghost-button" disabled={busy} onClick={() => confirm(run.id, false)}>取消</button><button className="primary-button" disabled={busy} onClick={() => confirm(run.id, true)}><Check size={16}/> 直接執行</button></div>}</div>}{run.result && <div className="result-block"><p className="answer">{run.result.answer}</p>{run.result.charts.map(chart => <div className="chart-card" key={chart.id}><div className="chart-card-head"><strong>{chart.title}</strong><div><a href={`/api/runs/${run.id}/charts/${chart.id}.csv`}><Download size={14}/> CSV</a></div></div><Suspense fallback={<div className="loading-card">正在載入圖表…</div>}><ChartPlot figure={chart.figure} title={chart.title}/></Suspense><div className="chart-foot">{chart.summary.numeric_columns ? `${String(chart.summary.rows)} 個數值欄位` : `圖表資料 ${String(chart.summary.rows)} 筆`} · {chart.summary.filtered_rows ? `分析 ${String(chart.summary.filtered_rows)} 筆 · ` : ''}來源 {String(chart.summary.source_rows)} 筆 <span>右上角相機圖示可下載 PNG</span></div></div>)}{run.result.limitations.length > 0 && <div className="limitations"><strong>資料限制</strong>{run.result.limitations.map((item, i) => <p key={i}>{item}</p>)}</div>}<a className="report-link" href={`/api/runs/${run.id}/report.html`}><Download size={15}/> 下載 HTML 報告</a></div>}</div></div></div>)}
          <div ref={endRef}/>
        </div><div className="composer-wrap"><div className="composer"><textarea rows={2} placeholder={active ? '請先完成目前的分析計畫…' : '描述你想從資料中了解什麼…'} value={prompt} disabled={active || busy} onChange={e => setPrompt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit() } }}/><button disabled={!prompt.trim() || active || busy} onClick={() => submit()} aria-label="送出問題"><Send size={18}/></button></div><small>按 Enter 送出 · Shift + Enter 換行</small></div></div>}
      </> : <div className="welcome"><div className="welcome-icon"><UploadCloud size={34}/></div><div className="eyebrow">WELCOME TO INSIGHT PILOT</div><h1>讓資料，說出更多故事。</h1><p>上傳 CSV 或 Excel，直接告訴 AI 你想知道什麼。從分析計畫到互動圖表，一步一步陪你找到答案。</p><button className="primary-button big" onClick={() => setUploadOpen(true)}><Plus size={19}/> 匯入第一份資料 <ArrowRight size={18}/></button><div className="welcome-features"><span><Check size={15}/> 無需撰寫程式</span><span><Check size={15}/> 分析前先確認</span><span><Check size={15}/> 互動圖表</span></div></div>}
      {message && <div className="toast"><span>{message}</span><button onClick={() => setMessage('')}><X size={16}/></button></div>}
    </main>
    {uploadOpen && <UploadModal onClose={() => setUploadOpen(false)} onUploaded={onUploaded}/>}
  </div>
}

function UploadModal({ onClose, onUploaded }: { onClose: () => void; onUploaded: (dataset: Dataset) => void }) {
  const [file, setFile] = useState<File | null>(null)
  const [sheets, setSheets] = useState<string[]>([])
  const [sheet, setSheet] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)
  async function select(next: File | null) {
    if (!next) return
    setFile(next); setError(''); setSheets([]); setSheet('')
    if (/\.xlsx?$/i.test(next.name)) {
      const form = new FormData(); form.append('file', next)
      try { const response = await api<{sheets: string[]}>('/datasets/sheets', { method: 'POST', body: form }); setSheets(response.sheets); setSheet(response.sheets[0] || '') }
      catch (e) { setError((e as Error).message) }
    }
  }
  async function upload() {
    if (!file) return
    setLoading(true); setError('')
    const form = new FormData(); form.append('file', file); if (sheet) form.append('sheet', sheet)
    try { onUploaded(await api<Dataset>('/datasets', { method: 'POST', body: form })) }
    catch (e) { setError((e as Error).message) }
    finally { setLoading(false) }
  }
  return <div className="modal-backdrop" onMouseDown={onClose}><div className="modal" onMouseDown={e => e.stopPropagation()}><div className="modal-head"><div><div className="eyebrow">NEW DATASET</div><h2>匯入資料</h2></div><button onClick={onClose}><X size={20}/></button></div><div className="dropzone" onClick={() => fileRef.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); select(e.dataTransfer.files[0]) }}><input ref={fileRef} type="file" accept=".csv,.xlsx,.xls" hidden onChange={e => select(e.target.files?.[0] || null)}/><div className="drop-icon"><UploadCloud size={28}/></div><strong>{file ? file.name : '拖曳檔案至此，或點擊選擇'}</strong><p>CSV、XLSX、XLS · 最大 50 MB · 最多 20 萬列</p></div>{sheets.length > 1 && <label className="field-label">選擇工作表 <select value={sheet} onChange={e => setSheet(e.target.value)}>{sheets.map(s => <option key={s}>{s}</option>)}</select><ChevronDown size={16}/></label>}{error && <p className="form-error">{error}</p>}<div className="modal-actions"><button className="ghost-button" onClick={onClose}>取消</button><button className="primary-button" disabled={!file || loading} onClick={upload}>{loading ? '正在匯入…' : '匯入資料'} <ArrowRight size={15}/></button></div></div></div>
}

function DataPreview({ dataset, onChange }: { dataset: Dataset; onChange: (dataset: Dataset) => void }) {
  const [error, setError] = useState('')
  async function changeType(column: string, dtype: string) {
    try { onChange(await api<Dataset>(`/datasets/${dataset.id}/type`, { method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({column, dtype}) })) }
    catch (e) { setError((e as Error).message) }
  }
  async function changeRole(column: string, role: string) {
    try { onChange(await api<Dataset>(`/datasets/${dataset.id}/role`, { method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({column, role}) })) }
    catch (e) { setError((e as Error).message) }
  }
  return <div className="data-panel"><div className="section-heading"><div><div className="eyebrow">DATA OVERVIEW</div><h2>資料概覽</h2><p>檢查欄位、缺值與前 8 筆資料；必要時修正欄位型別與分析角色。</p></div><span className="rows-pill">{dataset.rows.toLocaleString()} 列</span></div>{error && <div className="error-card">{error}</div>}<div className="columns-grid">{dataset.columns.map(c => <div className="column-card" key={c.name}><div className="column-card-top"><span className="column-symbol">{c.dtype === 'number' ? '#' : c.dtype === 'date' ? '◷' : 'Aa'}</span><strong title={c.name}>{c.name}</strong><select value={c.dtype} onChange={e => changeType(c.name, e.target.value)}><option value="text">文字</option><option value="number">數值</option><option value="date">日期</option></select></div><div className="column-meta"><span>不重複值 {c.unique.toLocaleString()}</span><span>缺值 {c.missing.toLocaleString()}</span></div><label className="column-role">分析角色 <select aria-label={`${c.name} 分析角色`} value={c.role} onChange={e => changeRole(c.name, e.target.value)}><option value="measure" disabled={c.dtype !== 'number'}>數值指標</option><option value="category">分類</option><option value="identifier">識別碼</option></select></label><div className="column-sample">{c.sample.join(' · ') || '—'}</div><div className="missing-track"><i style={{width: `${dataset.rows ? (c.missing / dataset.rows) * 100 : 0}%`}}/></div></div>)}</div><div className="table-card"><div className="table-title"><FileSpreadsheet size={18}/>資料預覽 <span>前 {dataset.preview.length} 筆</span></div><div className="table-scroll"><table><thead><tr>{dataset.columns.map(c => <th key={c.name}>{c.name}</th>)}</tr></thead><tbody>{dataset.preview.map((row, i) => <tr key={i}>{dataset.columns.map(c => <td key={c.name}>{row[c.name] == null ? <em>空值</em> : String(row[c.name])}</td>)}</tr>)}</tbody></table></div></div></div>
}

export default App
