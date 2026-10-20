import { useState } from 'react'
import { X } from 'lucide-react'
import { api, type Dataset, type Session } from './api'

export default function DatasetPicker({datasets, session, onClose, onSaved}: {
  datasets: Dataset[]; session: Session; onClose: () => void; onSaved: (session: Session) => void
}) {
  const [ids, setIds] = useState(session.dataset_ids)
  const [query, setQuery] = useState('')
  const [preview, setPreview] = useState<Dataset | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const available = [...datasets, ...session.datasets.filter(d => !datasets.some(a => a.id === d.id))]
  const shown = available.filter(d => `${d.name} ${d.sheet || ''} ${d.description}`.toLowerCase().includes(query.toLowerCase()))
  function toggle(id: string) {setIds(current => current.includes(id) ? current.filter(x => x !== id) : [...current, id])}
  async function save() {
    setBusy(true); setError('')
    try {onSaved(await api<Session>(`/sessions/${session.id}/datasets`, {method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({dataset_ids: ids})}))}
    catch(e) {setError((e as Error).message)}
    finally {setBusy(false)}
  }
  return <div className="modal-backdrop"><div className="modal dataset-picker" role="dialog" aria-modal="true" aria-label="選擇分析資料">
    <div className="modal-head"><div><h2>選擇分析資料</h2><p>可加入多份已上傳的資料，共同分析。</p></div><button aria-label="關閉資料選擇器" disabled={busy} onClick={onClose}><X size={20}/></button></div>
    <input className="dataset-search" aria-label="搜尋資料" placeholder="搜尋名稱或說明" value={query} onChange={e => setQuery(e.target.value)}/>
    {!available.length && <p>尚未上傳資料，請先到「資料管理」匯入檔案。</p>}
    {available.length > 0 && !shown.length && <p>沒有符合搜尋的資料。</p>}
    <div className="picker-list">{shown.map(d => <div className="picker-row" key={d.id}><label><input type="checkbox" checked={ids.includes(d.id)} disabled={busy || (d.archived && !ids.includes(d.id))} onChange={() => toggle(d.id)}/><span><strong>{d.name}</strong><small>{d.rows.toLocaleString()} 列 · {d.columns.length} 欄{d.sheet ? ` · ${d.sheet}` : ''}{d.archived ? ' · 已封存，請取消勾選' : ''}</small></span></label><button className="ghost-button" onClick={() => setPreview(d)}>預覽</button></div>)}</div>
    {preview && <div className="picker-preview"><h3>{preview.name}</h3><p>{preview.description || '尚未填寫資料集說明'}</p><div className="table-scroll"><table><thead><tr>{preview.columns.map(c => <th key={c.name}>{c.name}<small>{c.description}{c.unit ? `（${c.unit}）` : ''}{c.codes ? ` · ${c.codes}` : ''}</small></th>)}</tr></thead><tbody>{preview.preview.map((row,i) => <tr key={i}>{preview.columns.map(c => <td key={c.name}>{row[c.name] == null ? '空值' : String(row[c.name])}</td>)}</tr>)}</tbody></table></div></div>}
    {error && <p className="form-error" role="alert">{error}</p>}
    <div className="modal-actions"><span>已選 {ids.length} 份資料</span><button className="ghost-button" disabled={busy} onClick={onClose}>取消</button><button className="primary-button" disabled={busy || available.some(d => d.archived && ids.includes(d.id))} onClick={save}>{busy ? '保存中…' : '套用資料'}</button></div>
  </div></div>
}
