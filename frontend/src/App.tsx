import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { Activity, ArrowRight, BarChart3, Check, ChevronDown, CircleHelp, Database, Download, FileSpreadsheet, FileText, Menu, Plus, Send, Sparkles, Trash2, UploadCloud, X } from 'lucide-react'
import PlanContext from './PlanContext'
import ExecutionProgress from './ExecutionProgress'
import DataEditor from './DataEditor'
import DatasetPicker from './DatasetPicker'
import RunTrace from './RunTrace'
import { api, json, displaySourceText, isLegacyPlan, type ChartSpec, type Dataset, type Run, type Session, type SessionSummary } from './api'

const examples = ['比較每月趨勢，找出最高點', '各類別的數值排名前十', '這份資料有哪些值得注意的分布？']
const ChartPlot = lazy(() => import('./ChartPlot'))
function visibleRunError(error: string): string {
  if (error.includes('pydantic.dev') || (error.includes('List should have at most') && error.includes('JoinParams'))) {
    return '分析計畫未通過驗證：圖表數量超出上限，或合併步驟缺少關聯欄位。請補充想優先分析的問題後重新規劃；本次尚未執行分析。'
  }
  return error
}

const statusText: Record<string, string> = { planning: '正在理解需求並檢查可行方案…', awaiting_confirmation: '等待確認計畫', needs_clarification: '需要補充分析定義', running: '正在計算與繪圖…', completed: '分析完成', failed: '分析失敗', cancelled: '已取消', superseded: '已更新計畫' }

function chartDescription(chart: ChartSpec): string {
  if (chart.reshape === 'binary_indicators') return `${chart.x} × ${(chart.columns || []).join(' / ')} → 發生件數`
  if (chart.chart_type === 'heatmap') return `${chart.columns?.join('、') || '非識別碼的數值欄位'} → Pearson 相關係數`
  if (chart.chart_type === 'pivot') return `${chart.x} × ${chart.series} → ${chart.y || '筆數'} · ${chart.aggregation}`
  if (chart.chart_type === 'table') return `依 ${chart.x} 排列的完整數值表`
  return `${chart.x} → ${chart.y || '筆數'} · ${chart.aggregation}${chart.series ? ` · 依 ${chart.series} 分組` : ''}${chart.transform !== 'none' ? ` · ${chart.transform}` : ''}${chart.date_grain ? ` · ${chart.date_grain}` : ''}${chart.top_n ? ` · 前 ${chart.top_n} 名` : ''}`
}

function SourceSummary({sources}: {sources: Dataset[]}) {
  if (!sources.length) return null
  return <div className="source-summary" aria-label="本次分析資料來源">{sources.map(d => <span key={d.id}>{d.name}{d.sheet ? ` · ${d.sheet}` : ''} · v{d.version} · {d.rows.toLocaleString()} 列</span>)}</div>
}

function sourceRows(counts: unknown, sources: Dataset[], fallback: unknown): string {
  if (!counts || typeof counts !== 'object') return `${String(fallback)} 筆`
  return Object.entries(counts).map(([key, value]) => `${sources.find(d => d.source === key)?.name || (key === 'source' ? sources[0]?.name || '原始資料' : key)} ${value} 筆`).join('、')
}

function ClarificationForm({run, busy, onSubmit}: {run: Run; busy: boolean; onSubmit: (text: string) => void}) {
  const questions = run.clarification_questions?.length
    ? run.clarification_questions
    : [{question: run.error || '請補充分析定義', options: run.clarification_options || []}]
  const [choices, setChoices] = useState<Record<number, string>>({})
  const [custom, setCustom] = useState<Record<number, string>>({})
  const answer = (index: number) => choices[index] === '__custom__' || !questions[index].options.length
    ? (custom[index] || '').trim()
    : choices[index]
  const complete = questions.every((_, index) => Boolean(answer(index)))

  return <div className="revision-box clarification-box">
    <div className="clarification-questions">{questions.map((item, index) => <fieldset key={`${index}-${item.question}`}>
      <legend><span>{String(index + 1).padStart(2, '0')}</span>{item.question}</legend>
      {item.options.length > 0 && <div className="clarification-options" role="radiogroup" aria-label={`第 ${index + 1} 題選項`}>
        {item.options.map(option => <label key={option}><input type="radio" name={`clarification-${run.id}-${index}`} value={option} checked={choices[index] === option} onChange={() => setChoices(current => ({...current, [index]: option}))}/><span>{option}</span></label>)}
        <label><input type="radio" name={`clarification-${run.id}-${index}`} value="__custom__" checked={choices[index] === '__custom__'} onChange={() => setChoices(current => ({...current, [index]: '__custom__'}))}/><span>自行輸入</span></label>
      </div>}
      <textarea aria-label={`第 ${index + 1} 題自行輸入`} placeholder="若選項都不符合，請在這裡補充" value={custom[index] || ''} onFocus={() => setChoices(current => ({...current, [index]: '__custom__'}))} onChange={event => { setCustom(current => ({...current, [index]: event.target.value})); setChoices(current => ({...current, [index]: '__custom__'})) }}/>
    </fieldset>)}</div>
    <button className="primary-button" disabled={busy || !complete} onClick={() => onSubmit(questions.map((item, index) => `問題 ${index + 1}：${item.question}\n回答：${answer(index)}`).join('\n'))}>送出回答並重新規劃</button>
  </div>
}

function App() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [selected, setSelected] = useState<Dataset | null>(null)
  const [sessions, setSessions] = useState<SessionSummary[]>([])
  const [session, setSession] = useState<Session | null>(null)
  const [view, setView] = useState<'data' | 'analysis'>(() => localStorage.getItem('insight-view') === 'analysis' ? 'analysis' : 'data')
  const [prompt, setPrompt] = useState('')
  const [busySession, setBusySession] = useState<string | null>(null)
  const busy = !!session && busySession === session.id
  const [message, setMessage] = useState('')
  const [uploadOpen, setUploadOpen] = useState(false)
  const [pickerOpen, setPickerOpen] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [reviseId, setReviseId] = useState<string | null>(null)
  const [revision, setRevision] = useState('')
  const [demoMode, setDemoMode] = useState<boolean | null>(null)
  const [llmConfigured, setLlmConfigured] = useState(false)
  const [llmBackend, setLlmBackend] = useState<'openai' | 'codex'>('openai')
  const [llmModel, setLlmModel] = useState<string | null>(null)
  const [llmEffort, setLlmEffort] = useState<string | null>(null)
  const [llmError, setLlmError] = useState<string | null>(null)
  const [aiSuggestions, setAiSuggestions] = useState(false)
  const [multiAvailable, setMultiAvailable] = useState(false)
  const [dirty, setDirty] = useState(false)
  const [loadingSession, setLoadingSession] = useState(false)
  const [creating, setCreating] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)
  const activeId = useRef<string | null>(null)
  const loadGeneration = useRef(0)
  const sessionRevision = useRef(0)
  const watchedRuns = useRef(new Map<string, EventSource>())

  const active = !!session?.runs.some(r => ['planning', 'running', 'awaiting_confirmation'].includes(r.status))
  function leaveEditor() { return !dirty || window.confirm('欄位說明尚未保存，要放棄修改嗎？') }
  function navigate(next: 'data' | 'analysis') {
    if (next === view) { setSidebarOpen(false); return }
    if (!leaveEditor()) return
    setDirty(false); setView(next); setSidebarOpen(false); localStorage.setItem('insight-view', next)
  }
  async function refreshDatasets() {
    const all = await api<Dataset[]>('/datasets')
    setDatasets(all)
    setSelected(current => all.find(d => d.id === (current?.id || localStorage.getItem('insight-dataset'))) || all[0] || null)
  }
  async function refreshSessions() { setSessions(await api<SessionSummary[]>('/sessions')) }
  function showSession(data: Session) {
    ++sessionRevision.current
    activeId.current = data.id
    setSession(data); setPrompt(''); setRevision(''); setReviseId(null); setPickerOpen(false)
    localStorage.setItem('insight-session', data.id)
    data.runs.filter(r => ['planning', 'running'].includes(r.status)).forEach(r => watch(r.id, data.id))
  }
  async function openSession(id: string) {
    if (!leaveEditor()) return
    setDirty(false); setView('analysis'); setSidebarOpen(false); localStorage.setItem('insight-view', 'analysis')
    const generation = ++loadGeneration.current
    activeId.current = id; setSession(null); setLoadingSession(true); setPickerOpen(false)
    try { const data = await api<Session>(`/sessions/${id}`); if (loadGeneration.current === generation) showSession(data) }
    catch(e) { if (loadGeneration.current === generation) setMessage((e as Error).message) }
    finally { if (loadGeneration.current === generation) setLoadingSession(false) }
  }
  async function newSession() {
    if (!leaveEditor() || creating) return
    setCreating(true)
    const generation = ++loadGeneration.current
    try {
      const data = await api<Session>('/sessions', json({dataset_ids: []}))
      await refreshSessions()
      if (loadGeneration.current === generation) {
        setDirty(false); setView('analysis'); localStorage.setItem('insight-view', 'analysis')
        showSession(data); setPickerOpen(true); setSidebarOpen(false); setLoadingSession(false)
      }
    } catch(e) { setMessage((e as Error).message) }
    finally { setCreating(false) }
  }
  useEffect(() => {
    refreshDatasets().catch(e => setMessage(e.message))
    refreshSessions().catch(e => setMessage(e.message))
    const id = localStorage.getItem('insight-session')
    if (id) {
      const generation = ++loadGeneration.current
      api<Session>(`/sessions/${id}`).then(data => { if (generation === loadGeneration.current) showSession(data) }).catch(() => localStorage.removeItem('insight-session'))
    }
    let mounted = true
    async function refreshMode() {
      try {
        const mode = await api<{demo_mode: boolean; llm_configured: boolean; llm_backend: 'openai' | 'codex'; llm_model: string | null; llm_effort: string | null; llm_error: string | null; column_ai_suggestions: boolean; multi_dataset_analysis: boolean}>('/health', {cache: 'no-store'})
        if (mounted) { setDemoMode(mode.demo_mode); setLlmConfigured(mode.llm_configured); setLlmBackend(mode.llm_backend); setLlmModel(mode.llm_model); setLlmEffort(mode.llm_effort); setLlmError(mode.llm_error); setAiSuggestions(mode.column_ai_suggestions); setMultiAvailable(mode.multi_dataset_analysis) }
      } catch { /* Keep last known configuration. */ }
    }
    refreshMode()
    const timer = window.setInterval(refreshMode, 5000)
    window.addEventListener('focus', refreshMode)
    return () => {
      mounted = false; ++loadGeneration.current; window.clearInterval(timer); window.removeEventListener('focus', refreshMode)
      watchedRuns.current.forEach(source => source.close()); watchedRuns.current.clear()
    }
  }, [])
  useEffect(() => {
    if (!session) return
    const id = session.id
    const refresh = async () => {
      const revision = sessionRevision.current
      try {
        const updated = await api<Session>(`/sessions/${id}`, {cache: 'no-store'})
        setSession(current => current?.id === id && sessionRevision.current === revision ? updated : current)
        updated.runs.filter(r => ['planning', 'running'].includes(r.status)).forEach(r => watch(r.id, id))
      } catch { /* SSE or the next refresh can recover. */ }
    }
    const timer = window.setInterval(refresh, 10000)
    window.addEventListener('focus', refresh)
    return () => { window.clearInterval(timer); window.removeEventListener('focus', refresh) }
  }, [session?.id])
  useEffect(() => { endRef.current?.scrollIntoView({behavior: 'smooth'}) }, [session?.id, session?.runs.length, session?.runs.at(-1)?.status])
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty) { e.preventDefault(); e.returnValue = '' } }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  function watch(runId: string, sessionId: string) {
    if (watchedRuns.current.has(runId)) return
    const source = new EventSource(`/api/runs/${runId}/events`)
    watchedRuns.current.set(runId, source)
    source.addEventListener('run', event => {
      const run = JSON.parse((event as MessageEvent).data) as Run
      if (activeId.current === sessionId) ++sessionRevision.current
      setSession(current => current?.id === sessionId ? {...current, runs: current.runs.some(r => r.id === run.id) ? current.runs.map(r => r.id === run.id ? (['completed', 'failed', 'cancelled', 'superseded'].includes(r.status) || (r.status === 'awaiting_confirmation' && run.status === 'planning') ? r : run) : r) : [...current.runs, run]} : current)
      if (!['planning', 'running'].includes(run.status)) { source.close(); watchedRuns.current.delete(runId); refreshSessions().catch(() => {}) }
    })
    source.onerror = () => {
      source.close(); watchedRuns.current.delete(runId)
      if (activeId.current === sessionId) setMessage('連線中斷，正在重新查詢分析狀態')
    }
  }
  async function submit(text = prompt) {
    if (!text.trim() || !session?.dataset_ids.length || busy || active) return
    const id = session.id
    setMessage(''); setBusySession(id)
    try {
      const run = await api<Run>('/runs', json({session_id: id, text: text.trim()}))
      if (activeId.current === id) ++sessionRevision.current
      setSession(current => current?.id === id ? {...current, runs: [...current.runs, run]} : current)
      if (activeId.current === id) setPrompt('')
      watch(run.id, id); await refreshSessions()
    } catch(e) { if (activeId.current === id) setMessage((e as Error).message) }
    finally { setBusySession(current => current === id ? null : current) }
  }
  async function confirm(runId: string, approved: boolean) {
    if (!session) return
    const target = session.runs.find(run => run.id === runId)
    if (approved && target?.plan && isLegacyPlan(target.plan)) {
      await revise(runId, '依原始需求使用新版可組合 DAG 重新規劃；保留既有歷史紀錄。')
      return
    }
    const id = session.id
    setBusySession(id); setMessage('')
    try {
      const run = await api<Run>(`/runs/${runId}/confirm`, json({approved}))
      if (activeId.current === id) ++sessionRevision.current
      setSession(current => current?.id === id ? {...current, runs: current.runs.map(r => r.id === run.id ? run : r)} : current)
      if (approved) watch(runId, id)
    } catch(e) { if (activeId.current === id) setMessage((e as Error).message) }
    finally { setBusySession(current => current === id ? null : current) }
  }
  async function revise(runId: string, instructions = revision) {
    if (!instructions.trim() || !session) return
    const id = session.id
    setBusySession(id); setMessage('')
    try {
      const run = await api<Run>(`/runs/${runId}/revise`, json({instructions: instructions.trim()}))
      if (activeId.current === id) ++sessionRevision.current
      setSession(current => current?.id === id ? {...current, runs: [...current.runs.map(r => r.id === runId ? (r.status === 'failed' ? r : {...r, status: 'superseded'}) : r), run]} : current)
      if (activeId.current === id) { setRevision(''); setReviseId(null) }
      watch(run.id, id)
    } catch(e) { if (activeId.current === id) setMessage((e as Error).message) }
    finally { setBusySession(current => current === id ? null : current) }
  }
  function onUploaded(dataset: Dataset) {
    setDatasets(current => [dataset, ...current]); setSelected(dataset); setDirty(false)
    localStorage.setItem('insight-dataset', dataset.id); localStorage.setItem('insight-view', 'data')
    setUploadOpen(false); setView('data'); setMessage('資料已匯入，可補充欄位說明並保存')
  }
  async function removeSelected() {
    if (!selected || !window.confirm(`封存「${selected.name}」？歷史對話與結果會保留。`)) return
    try {
      await api(`/datasets/${selected.id}`, {method: 'DELETE'})
      setDirty(false); await refreshDatasets()
      if (session) { const updated = await api<Session>(`/sessions/${session.id}`); setSession(current => current?.id === updated.id ? updated : current) }
    } catch(e) { setMessage((e as Error).message) }
  }
  async function removeSession() {
    if (!session || active || busy) return
    const id = session.id
    const title = sessions.find(item => item.id === id)?.title || '這個對話'
    if (!window.confirm(`永久刪除「${title}」？分析紀錄、圖表與報告將無法復原；資料集不會刪除。`)) return
    setBusySession(id); setMessage('')
    try {
      await api(`/sessions/${id}`, {method: 'DELETE'})
      setSessions(current => current.filter(item => item.id !== id))
      if (activeId.current === id) {
        ++loadGeneration.current; ++sessionRevision.current
        activeId.current = null; setSession(null); setPickerOpen(false)
        if (localStorage.getItem('insight-session') === id) localStorage.removeItem('insight-session')
      }
      setMessage('對話已永久刪除；資料集仍保留。')
    } catch(e) { setMessage((e as Error).message) }
    finally { setBusySession(current => current === id ? null : current) }
  }
  function selectDataset(d: Dataset) {
    if (selected?.id === d.id) { setSidebarOpen(false); return }
    if (!leaveEditor()) return
    setDirty(false); setSelected(d); setSidebarOpen(false); localStorage.setItem('insight-dataset', d.id)
  }

  return <div className="app-shell">
    <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
      <div className="brand"><span className="brand-icon"><Activity size={22}/></span><span>Insight<span className="brand-accent">Pilot</span><small>AI 數據分析工作台</small></span><button aria-label="關閉導覽選單" className="mobile-close" onClick={() => setSidebarOpen(false)}><X size={18}/></button></div>
      <nav className="workspace-nav"><button className={view === 'data' ? 'active' : ''} onClick={() => navigate('data')}><Database size={17}/>資料管理</button><button className={view === 'analysis' ? 'active' : ''} onClick={() => navigate('analysis')}><Sparkles size={17}/>分析對話</button></nav>
      {view === 'data' ? <>
        <button className="new-data" onClick={() => { if (leaveEditor()) setUploadOpen(true) }}><Plus size={17}/> 匯入新資料 <ArrowRight size={16}/></button>
        <div className="side-label">你的資料集 <span>{datasets.length}</span></div>
        <div className="dataset-list">{datasets.map(d => <button key={d.id} className={`dataset-item ${selected?.id === d.id ? 'selected' : ''}`} onClick={() => selectDataset(d)}><FileSpreadsheet size={19}/><span><strong>{d.name}</strong><small>{d.rows.toLocaleString()} 筆 · {d.columns.length} 欄{d.sheet ? ` · ${d.sheet}` : ''}</small></span></button>)}</div>
      </> : <>
        <button className="new-data" disabled={creating} onClick={newSession}><Plus size={17}/> 新對話 <ArrowRight size={16}/></button>
        <div className="side-label">分析對話 <span>{sessions.length}</span></div>
        <div className="dataset-list">{sessions.map(s => <button key={s.id} className={`dataset-item ${session?.id === s.id ? 'selected' : ''}`} onClick={() => openSession(s.id)}><FileText size={19}/><span><strong>{s.title}</strong><small>{s.dataset_ids.length} 份資料</small></span></button>)}</div>
      </>}
      <div className="side-bottom"><div className="side-tip"><Sparkles size={17}/><span>資料保存一次，在不同對話探索。</span></div><div className="side-mode"><span className="mode-dot"/>{demoMode === null ? '檢查設定中' : demoMode ? '示範模式' : llmConfigured ? `真實 Agent · ${llmBackend === 'codex' ? 'Codex SDK' : 'OpenAI API'}${llmModel ? ` · ${llmModel}` : ''}${llmBackend === 'codex' && llmEffort ? ` · effort ${llmEffort}` : ''}` : `${llmBackend === 'codex' ? 'Codex SDK' : 'OpenAI API'} 尚未就緒`}</div></div>
    </aside>
    <main className="main">
      <header className="topbar"><button aria-label="開啟導覽選單" className="menu-button" onClick={() => setSidebarOpen(true)}><Menu size={20}/></button><div className="breadcrumb">工作台 <span>/</span> <strong>{view === 'data' ? '資料管理' : '分析對話'}</strong></div><button className="help-button" title="使用說明" onClick={() => setMessage('在資料管理上傳並補充欄位說明，再到分析對話建立新對話並加入資料。')}><CircleHelp size={19}/></button></header>
      {view === 'data' ? selected ? <>
        <section className="dataset-hero"><div><div className="eyebrow">DATA LIBRARY</div><h1>{selected.name}</h1><p>補充欄位的業務意義，讓每次分析都有共同依據。</p><div className="hero-stats"><span><Database size={15}/>{selected.rows.toLocaleString()} 筆資料</span><span>{selected.columns.length} 個欄位</span><span>版本 {selected.version}</span></div></div><button className="delete-button" onClick={removeSelected}><Trash2 size={15}/>封存資料</button></section>
        <DataEditor key={selected.id} dataset={selected} aiSuggestions={aiSuggestions} onDirty={setDirty} onChange={updated => {setSelected(current => current?.id === updated.id ? updated : current); setDatasets(all => all.map(d => d.id === updated.id ? updated : d))}}/>
      </> : <div className="welcome"><div className="welcome-icon"><UploadCloud size={34}/></div><h1>建立你的資料庫</h1><p>上傳 CSV 或 Excel，補充欄位說明後，即可在不同分析對話重複使用。</p><button className="primary-button big" onClick={() => setUploadOpen(true)}><Plus size={19}/>匯入第一份資料</button></div>
      : loadingSession ? <div className="loading-card">正在載入對話…</div> : !session ? <div className="welcome"><div className="welcome-icon"><Sparkles size={34}/></div><h1>開始新的分析</h1><p>建立對話，選擇已上傳的資料，再描述想了解的問題。</p><button className="primary-button big" disabled={creating} onClick={newSession}><Plus size={19}/>新對話</button></div> : <>
        <section className="conversation-sources"><div><h1>{sessions.find(s => s.id === session.id)?.title || '新對話'}</h1><p>本對話使用的資料</p><div className="source-summary">{session.datasets.map(d => <span key={d.id}>{d.name}{d.sheet ? ` · ${d.sheet}` : ''}{d.archived ? '（已封存，請移除）' : ''}</span>)}{!session.datasets.length && <span>尚未加入資料</span>}</div></div><div className="conversation-actions"><button className="ghost-button" disabled={active || busy} onClick={() => {refreshDatasets().catch(e => setMessage(e.message)); setPickerOpen(true)}}><Database size={16}/>選擇資料</button><button className="delete-button" disabled={active || busy} onClick={removeSession}><Trash2 size={15}/>刪除對話</button></div></section>
        {session.dataset_ids.length > 1 && !multiAvailable && <div className="error-card">多表分析需要真實 Agent 與可用的模型服務。</div>}
<div className="workspace"><div className="conversation">{demoMode === false && !llmConfigured && <div className="error-card config-warning">{llmBackend === 'codex' ? `Codex SDK 尚未就緒：${llmError || '請先執行 codex login'}，然後重新啟動後端。` : 'OpenAI API 尚未設定：請在 .env 填入 OPENAI_API_KEY，然後重新啟動後端。'}</div>}
          {(!session || session.runs.length === 0) && <div className="empty-chat"><div className="empty-icon"><Sparkles size={27}/></div><h2>你想從資料中發現什麼？</h2><p>描述你關心的問題，AI 會先規劃分析方式與圖表，待你確認後再開始。</p><div className="suggestions">{examples.map(x => <button key={x} onClick={() => setPrompt(x)}><Sparkles size={14}/>{x}<ArrowRight size={14}/></button>)}</div></div>}
          {session?.runs.map(run => <div className="run-block" key={run.id}><div className="user-message"><div className="avatar user-avatar">你</div><div className="bubble">{run.display_prompt || run.prompt}</div></div><div className="agent-message"><div className="avatar agent-avatar"><Sparkles size={17}/></div><div className="agent-content"><div className="agent-name">Insight Pilot <span>· {statusText[run.status]}</span></div>{run.status === 'planning' || run.status === 'running' ? <div className="loading-card"><span className="spinner"/>{statusText[run.status]}</div> : null}<SourceSummary sources={run.sources || run.plan?.sources || []}/><ExecutionProgress records={run.execution_report}/><RunTrace runId={run.id} status={run.status}/>{run.error && run.status !== 'needs_clarification' && <div className="error-card">{visibleRunError(run.error)}</div>}{run.status === 'failed' && <div className="revision-box"><textarea aria-label="補充後重新分析" placeholder="例如：指定比較條件、限定母體或說明事件定義" value={reviseId === run.id ? revision : ''} onChange={e => { setReviseId(run.id); setRevision(e.target.value) }}/><div><button className="ghost-button" disabled={busy || active} onClick={() => revise(run.id, '依原始分析問題與已確認條件重新規劃；修正前次驗證指出的問題。')}>以原問題重新規劃</button><button className="primary-button" disabled={busy || active || reviseId !== run.id || !revision.trim()} onClick={() => revise(run.id)}>補充並重新分析</button></div></div>}{run.status === 'needs_clarification' && <ClarificationForm run={run} busy={busy} onSubmit={text => revise(run.id, text)}/>}{run.plan && run.status === 'awaiting_confirmation' && <div className="plan-card"><div className="plan-heading"><span className="plan-icon"><FileText size={17}/></span><div><strong>分析計畫</strong><small>可修改計畫，或直接開始分析</small></div><span className="plan-count">{run.plan.charts.length} 張圖表</span></div><p className="plan-goal">{run.plan.goal}</p>{run.plan.clarification && <p className="clarification">可補充：{run.plan.clarification}</p>}<PlanContext plan={run.plan}/><div className="plan-steps">{run.plan.steps.map((step, index) => <div key={index}><span>{String(index + 1).padStart(2, '0')}</span>{step}</div>)}</div><div className="plan-chart-list"><strong className="plan-presentation-label">呈現方式</strong>{run.plan.charts.map((c, i) => <div className="plan-chart" key={i}><div><BarChart3 size={15}/><strong>{c.title}</strong><span>{c.chart_type}</span></div><p>{displaySourceText(chartDescription(c), run.sources)}</p>{c.rate_filter && <small>比例分子：{c.rate_filter.column} {c.rate_filter.op} {c.rate_filter.value}；分母：每個 {c.x} 群組總筆數</small>}{c.filters.length > 0 && <small>篩選：{c.filters.map(f => `${f.column} ${f.op} ${f.value}`).join('、')}</small>}{c.rationale && <small>{c.rationale}</small>}</div>)}</div>{reviseId === run.id ? <div className="revision-box"><textarea value={revision} onChange={e => setRevision(e.target.value)} placeholder="例如：改成平均值，只看前 10 名"/><div><button className="ghost-button" onClick={() => setReviseId(null)}>返回</button><button className="primary-button" disabled={busy || !revision.trim()} onClick={() => revise(run.id)}>送出修改 <ArrowRight size={15}/></button></div></div> : <div className="plan-actions"><button className="ghost-button" disabled={busy} onClick={() => { setReviseId(run.id); setRevision('') }}>修改計畫</button><button className="ghost-button" disabled={busy} onClick={() => confirm(run.id, false)}>取消</button><button className="primary-button" disabled={busy} onClick={() => confirm(run.id, true)}><Check size={16}/> 直接執行</button></div>}</div>}{run.result && <div className="result-block"><p className="answer">{run.result.answer}</p>{run.result.charts.map(chart => <div className="chart-card" key={chart.id}><div className="chart-card-head"><strong>{chart.title}</strong><div><a href={`/api/runs/${run.id}/charts/${chart.id}.csv`}><Download size={14}/> CSV</a></div></div><Suspense fallback={<div className="loading-card">正在載入圖表…</div>}><ChartPlot figure={chart.figure} title={chart.title}/></Suspense><div className="chart-foot">{chart.summary.numeric_columns ? `${String(chart.summary.rows)} 個數值欄位` : `圖表資料 ${String(chart.summary.rows)} 筆`} · {chart.summary.filtered_rows ? `分析 ${String(chart.summary.filtered_rows)} 筆 · ` : ''}來源 {sourceRows(chart.summary.source_row_counts, run.sources || [], chart.summary.source_rows)} <span>右上角相機圖示可下載 PNG</span></div></div>)}{run.result.limitations.length > 0 && <div className="limitations"><strong>資料限制</strong>{run.result.limitations.map((item, i) => <p key={i}>{item}</p>)}</div>}<a className="report-link" href={`/api/runs/${run.id}/report.html`}><Download size={15}/> 下載 HTML 報告</a></div>}</div></div></div>)}
          <div ref={endRef}/>
        </div><div className="composer-wrap"><div className="composer"><textarea rows={2} placeholder={active ? '請先完成目前的分析計畫…' : '描述你想從資料中了解什麼…'} value={prompt} disabled={active || busy || !session?.dataset_ids.length || session.datasets.some(d => d.archived)} onChange={e => setPrompt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit() } }}/><button disabled={!prompt.trim() || active || busy || !session?.dataset_ids.length || session.datasets.some(d => d.archived)} onClick={() => submit()} aria-label="送出問題"><Send size={18}/></button></div><small>按 Enter 送出 · Shift + Enter 換行</small></div></div>
      </>}
      {message && <div className="toast" role="status"><span>{message}</span><button onClick={() => setMessage('')}><X size={16}/></button></div>}
    </main>
    {uploadOpen && <UploadModal onClose={() => setUploadOpen(false)} onUploaded={onUploaded}/>}
    {pickerOpen && session && <DatasetPicker key={session.id} datasets={datasets} session={session} onClose={() => setPickerOpen(false)} onSaved={updated => { ++sessionRevision.current; setSession(current => current?.id === updated.id ? updated : current); if (activeId.current === updated.id) setPickerOpen(false); refreshSessions().catch(e => setMessage(e.message)) }}/>}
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


export default App
