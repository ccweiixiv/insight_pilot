import { useEffect, useRef, useState } from 'react'
import { FileSpreadsheet, Sparkles } from 'lucide-react'
import { api, type Dataset, type Metadata } from './api'

function metadata(dataset: Dataset): Metadata {
  return {description: dataset.description || '', columns: dataset.columns.map(c => ({name: c.name, description: c.description || '', unit: c.unit || '', codes: c.codes || ''}))}
}

export default function DataEditor({dataset, aiSuggestions, onChange, onDirty}: {
  dataset: Dataset; aiSuggestions: boolean; onChange: (dataset: Dataset) => void; onDirty: (dirty: boolean) => void
}) {
  const [draft, setDraft] = useState<Metadata>(() => metadata(dataset))
  const [version, setVersion] = useState(dataset.version)
  const [suggestion, setSuggestion] = useState<Metadata | null>(null)
  const [chosen, setChosen] = useState<string[]>([])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(false)
  const [typePending, setTypePending] = useState(false)
  const mounted = useRef(true)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  function edit(next: Metadata) { setDraft(next); onDirty(true); setSaved(false) }
  function field(name: string, key: 'description' | 'unit' | 'codes', value: string) {
    edit({...draft, columns: draft.columns.map(c => c.name === name ? {...c, [key]: value} : c)})
  }
  async function save() {
    setPending(true); setError(''); setSaved(false)
    try {
      const updated = await api<Dataset>(`/datasets/${dataset.id}/metadata`, {method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({...draft, version})})
      if (!mounted.current) return
      onChange(updated); setVersion(updated.version); setDraft(metadata(updated)); onDirty(false); setSaved(true)
    } catch(e) { setError((e as Error).message) }
    finally { setPending(false) }
  }
  async function suggest() {
    setPending(true); setError('')
    try { setSuggestion(await api<Metadata>(`/datasets/${dataset.id}/metadata/suggestions`, {method: 'POST'})); setChosen([]) }
    catch(e) { setError((e as Error).message) }
    finally { setPending(false) }
  }
  function toggle(name: string) { setChosen(current => current.includes(name) ? current.filter(x => x !== name) : [...current, name]) }
  function apply() {
    if (!suggestion) return
    edit({description: chosen.includes('__dataset__') ? suggestion.description : draft.description,
      columns: draft.columns.map(c => chosen.includes(c.name) ? suggestion.columns.find(s => s.name === c.name) || c : c)})
    setSuggestion(null)
  }
  return <>
    <section className="metadata-editor">
      <div className="section-heading"><div><h2>資料與欄位說明</h2><p>說明會隨資料保存，作為分析時的業務背景；可留空並稍後補充。</p></div><div className="editor-actions">{aiSuggestions && <button className="ghost-button" disabled={pending || typePending} onClick={suggest}><Sparkles size={16}/>產生 AI 建議</button>}<button className="primary-button" disabled={pending || typePending} onClick={save}>{pending ? '處理中…' : '保存說明'}</button></div></div>
      <label className="metadata-field">資料集說明<textarea disabled={pending} aria-label="資料集說明" maxLength={4000} value={draft.description} onChange={e => edit({...draft, description: e.target.value})} placeholder="例如：每列代表一筆訂單，金額已含稅，資料期間為 2025 年。"/></label>
      {saved && <p role="status">說明已保存</p>}{error && <div role="alert" className="error-card">{error}</div>}
      {suggestion && <div className="suggestion-draft"><h3>AI 建議草稿</h3><p>勾選要套用的項目。套用後仍可修改，按「保存說明」才會存入資料庫。</p><label><input type="checkbox" checked={chosen.includes('__dataset__')} onChange={() => toggle('__dataset__')}/>資料集說明</label><p>{suggestion.description || '（留空）'}</p>
        {suggestion.columns.map(c => <div key={c.name}><label><input type="checkbox" checked={chosen.includes(c.name)} onChange={() => toggle(c.name)}/>{c.name}</label><p>意義：{c.description || '（留空）'}<br/>單位：{c.unit || '（留空）'}<br/>代碼：{c.codes || '（留空）'}</p></div>)}
        <div className="editor-actions"><button className="ghost-button" onClick={() => setSuggestion(null)}>捨棄建議</button><button className="primary-button" disabled={!chosen.length} onClick={apply}>套用勾選項目</button></div>
      </div>}
    </section>
    <DataPreview locked={pending} onPending={setTypePending} dataset={dataset} onChange={updated => {onChange(updated); setVersion(updated.version)}} fields={name => {
      const c = draft.columns.find(c => c.name === name)!
      return <div className="column-definition"><label>欄位意義<textarea disabled={pending} aria-label={`${name} 欄位意義`} maxLength={2000} value={c.description} onChange={e => field(name, 'description', e.target.value)}/></label><label>單位<input disabled={pending} aria-label={`${name} 單位`} maxLength={200} value={c.unit} onChange={e => field(name, 'unit', e.target.value)} placeholder="例如：元、公斤、%"/></label><label>代碼定義<textarea disabled={pending} aria-label={`${name} 代碼定義`} maxLength={4000} value={c.codes} onChange={e => field(name, 'codes', e.target.value)} placeholder="例如：0 = 未發生、1 = 已發生"/></label></div>
    }}/>
  </>
}
export function DataPreview({ dataset, onChange, fields, locked, onPending }: { locked?: boolean; onPending?: (value: boolean) => void; dataset: Dataset; onChange: (dataset: Dataset) => void; fields?: (name: string) => React.ReactNode }) {
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  async function changeType(column: string, dtype: string) {
    setPending(true); onPending?.(true); setError('')
    try { onChange(await api<Dataset>(`/datasets/${dataset.id}/type`, { method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({column, dtype}) })) }
    catch (e) { setError((e as Error).message) }
    finally { setPending(false); onPending?.(false) }
  }
  async function changeRole(column: string, role: string) {
    setPending(true); onPending?.(true); setError('')
    try { onChange(await api<Dataset>(`/datasets/${dataset.id}/role`, { method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({column, role}) })) }
    catch (e) { setError((e as Error).message) }
    finally { setPending(false); onPending?.(false) }
  }
  return <div className="data-panel"><div className="section-heading"><div><div className="eyebrow">DATA OVERVIEW</div><h2>資料概覽</h2><p>檢查欄位、缺值與前 8 筆資料；必要時修正欄位型別與分析角色。</p></div><span className="rows-pill">{dataset.rows.toLocaleString()} 列</span></div>{error && <div className="error-card">{error}</div>}<div className="columns-grid">{dataset.columns.map(c => <div className="column-card" key={c.name}><div className="column-card-top"><span className="column-symbol">{c.dtype === 'number' ? '#' : c.dtype === 'date' ? '◷' : 'Aa'}</span><strong title={c.name}>{c.name}</strong><select disabled={pending || locked} aria-label={`${c.name} 型別`} value={c.dtype} onChange={e => changeType(c.name, e.target.value)}><option value="text">文字</option><option value="number">數值</option><option value="date">日期</option></select></div><div className="column-meta"><span>不重複值 {c.unique.toLocaleString()}</span><span>缺值 {c.missing.toLocaleString()}</span></div><label className="column-role">分析角色 <select disabled={pending || locked} aria-label={`${c.name} 分析角色`} value={c.role} onChange={e => changeRole(c.name, e.target.value)}><option value="measure" disabled={c.dtype !== 'number'}>數值指標</option><option value="category">分類</option><option value="identifier">識別碼</option></select></label>{fields?.(c.name)}<div className="column-sample">{c.sample.join(' · ') || '—'}</div><div className="missing-track"><i style={{width: `${dataset.rows ? (c.missing / dataset.rows) * 100 : 0}%`}}/></div></div>)}</div><div className="table-card"><div className="table-title"><FileSpreadsheet size={18}/>資料預覽 <span>前 {dataset.preview.length} 筆</span></div><div className="table-scroll"><table><thead><tr>{dataset.columns.map(c => <th key={c.name}>{c.name}</th>)}</tr></thead><tbody>{dataset.preview.map((row, i) => <tr key={i}>{dataset.columns.map(c => <td key={c.name}>{row[c.name] == null ? <em>空值</em> : String(row[c.name])}</td>)}</tr>)}</tbody></table></div></div></div>
}
