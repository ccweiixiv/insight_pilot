// Record the README demo GIF with the real agent (not demo mode).
//
//   node scripts/record_demo.mjs
//
// Starts an isolated backend that uses the model settings from the project .env (temporary data
// directory, DEMO_MODE forced off) and a Vite dev server, uploads two small tables, then asks a
// question whose revenue definition is ambiguous so the agent asks before planning. Frames come
// from Chrome's screencast; scripts/demo_gif.py turns them into docs/images/demo.gif, speeding
// up the time spent waiting for the model. Makes real model calls. Needs `uv sync`, `npm ci` in
// frontend/, and a Playwright Chromium install.
import { spawn, spawnSync } from 'node:child_process'
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync, existsSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const frontend = join(root, 'frontend')
const output = join(root, 'docs', 'images', 'demo.gif')
const BACKEND_PORT = 18610
const FRONTEND_PORT = 15610
const VIEWPORT = { width: 1280, height: 800 }
const QUESTION = '用長條圖比較各地區的營收'
const MODEL_TIMEOUT = 300_000

if (!process.env.PLAYWRIGHT_BROWSERS_PATH && existsSync(join(frontend, '.playwright'))) {
  process.env.PLAYWRIGHT_BROWSERS_PATH = join(frontend, '.playwright')
}
const { chromium } = createRequire(join(frontend, 'package.json'))('@playwright/test')

const customers = [
  ['C01', '王小明', '北區'], ['C02', '林美華', '北區'], ['C03', '陳志強', '中區'],
  ['C04', '張雅婷', '中區'], ['C05', '李建宏', '南區'], ['C06', '黃淑芬', '南區'],
]
const orders = [
  ['O001', 'C01', '2025-01-05', 3200, '已完成'], ['O002', 'C02', '2025-01-09', 1800, '已完成'],
  ['O003', 'C03', '2025-01-12', 2500, '已完成'], ['O004', 'C01', '2025-01-18', 1500, '已取消'],
  ['O005', 'C04', '2025-01-21', 4100, '已完成'], ['O006', 'C05', '2025-01-25', 2800, '已完成'],
  ['O007', 'C06', '2025-02-02', 3600, '已完成'], ['O008', 'C02', '2025-02-06', 2200, '已退款'],
  ['O009', 'C03', '2025-02-10', 1900, '已完成'], ['O010', 'C05', '2025-02-14', 2700, '已完成'],
  ['O011', 'C06', '2025-02-19', 1200, '已取消'], ['O012', 'C04', '2025-02-23', 3300, '已完成'],
  ['O013', 'C01', '2025-03-01', 2600, '已完成'], ['O014', 'C99', '2025-03-04', 2100, '已完成'],
  ['O015', 'C05', '2025-03-08', 3900, '已完成'], ['O016', 'C02', '2025-03-12', 2900, '已完成'],
]
const csv = rows => rows.map(row => row.join(',')).join('\n') + '\n'
const tables = {
  'customers.csv': {
    body: csv([['id', 'name', 'region'], ...customers]),
    description: '客戶名單；每列一位客戶。',
  },
  'orders.csv': {
    body: csv([['order_id', 'customer_id', 'order_date', 'amount', 'status'], ...orders]),
    description: '訂單明細；每列一筆訂單，amount 單位為 TWD。',
  },
}

// The screencast has no mouse pointer, so draw one that follows real mouse events.
const CURSOR_SCRIPT = `
  addEventListener('DOMContentLoaded', () => {
    const cursor = document.createElement('div')
    cursor.innerHTML = '<svg width="22" height="26" viewBox="0 0 22 26"><path d="M2 2 L2 20 L7 15.5 L10.5 23 L13.5 21.6 L10 14.3 L17 14.3 Z" fill="#111" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>'
    Object.assign(cursor.style, { position: 'fixed', left: '-40px', top: '-40px', zIndex: 2147483647,
      pointerEvents: 'none', transition: 'transform 120ms' })
    document.body.appendChild(cursor)
    addEventListener('mousemove', e => { cursor.style.left = e.clientX - 2 + 'px'; cursor.style.top = e.clientY - 2 + 'px' }, true)
    addEventListener('mousedown', () => { cursor.style.transform = 'scale(0.82)' }, true)
    addEventListener('mouseup', () => { cursor.style.transform = 'scale(1)' }, true)
  })`

const children = []
function start(name, command, args, options) {
  const child = spawn(command, args, { ...options, detached: true, stdio: ['ignore', 'pipe', 'pipe'] })
  let log = ''
  child.stdout.on('data', chunk => { log += chunk })
  child.stderr.on('data', chunk => { log += chunk })
  child.on('exit', code => { child.exited = true; child.exitCode = code })
  children.push(child)
  return { name, child, log: () => log }
}
function stopAll() {
  for (const child of children) {
    if (!child.exited) {
      try { process.kill(-child.pid, 'SIGTERM') } catch { /* already gone */ }
    }
  }
}
async function waitFor(server, url, timeoutMs = 60_000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (server.child.exited) throw new Error(`${server.name} exited (code ${server.child.exitCode}):\n${server.log()}`)
    try { if ((await fetch(url)).ok) return } catch { /* not up yet */ }
    await new Promise(r => setTimeout(r, 500))
  }
  throw new Error(`${server.name} did not become ready at ${url}:\n${server.log()}`)
}

async function seed(api) {
  for (const [name, table] of Object.entries(tables)) {
    const form = new FormData()
    form.append('file', new Blob([table.body], { type: 'text/csv' }), name)
    const created = await (await fetch(`${api}/api/datasets`, { method: 'POST', body: form })).json()
    const saved = await fetch(`${api}/api/datasets/${created.id}/metadata`, {
      method: 'PATCH', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version: created.version, description: table.description, columns: [] }),
    })
    if (!saved.ok) throw new Error(`metadata for ${name}: ${saved.status} ${await saved.text()}`)
  }
}

// Pick an answer for each clarification question; the model words them differently every run.
function answerFor(question, options) {
  const rules = [
    [/狀態|取消|退款|status/i, /已完成/, '只計算已完成的訂單，已取消與已退款都不算'],
    [/customer_id|關聯|對應|合併|id/i, /customer_id|是|對應/, 'orders.customer_id 對應 customers.id；對不到客戶的訂單不算入任何地區，但請說明筆數'],
  ]
  for (const [topic, preferred, text] of rules) {
    if (topic.test(question)) {
      const option = options.find(item => preferred.test(item) && !/不|否/.test(item))
      return option ? { option } : { text }
    }
  }
  return options.length ? { option: options[0] } : { text: '依你的建議' }
}

async function record(baseUrl, framesDir) {
  const timeline = { phases: [], frames: [] }
  const mark = (kind, extra = {}) => timeline.phases.push({ kind, t: Date.now() / 1000, ...extra })
  const browser = await chromium.launch()
  try {
    const page = await browser.newPage({ viewport: VIEWPORT })
    await page.addInitScript(CURSOR_SCRIPT)
    await page.goto(baseUrl)
    await page.getByRole('button', { name: '分析對話', exact: true }).click()
    await page.mouse.move(VIEWPORT.width / 2, VIEWPORT.height / 2)

    const cdp = await page.context().newCDPSession(page)
    let count = 0
    cdp.on('Page.screencastFrame', async ({ data, metadata, sessionId }) => {
      const file = `frame-${String(count++).padStart(5, '0')}.png`
      writeFileSync(join(framesDir, file), Buffer.from(data, 'base64'))
      timeline.frames.push({ file, t: metadata.timestamp })
      try { await cdp.send('Page.screencastFrameAck', { sessionId }) } catch { /* closing */ }
    })
    await cdp.send('Page.startScreencast', { format: 'png', everyNthFrame: 1 })
    mark('start')

    const pause = ms => page.waitForTimeout(ms)
    async function click(locator) {
      await locator.scrollIntoViewIfNeeded()
      const box = await locator.boundingBox()
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: 18 })
      await pause(250)
      await locator.click()
      await pause(300)
    }
    async function scrollBy(pixels) {
      for (let moved = 0; moved < Math.abs(pixels); moved += 40) {
        await page.mouse.wheel(0, Math.sign(pixels) * 40)
        await pause(30)
      }
      await pause(400)
    }
    async function waitForModel(locator, label) {
      mark('wait-start', { label })
      await locator.waitFor({ timeout: MODEL_TIMEOUT })
      mark('wait-end', { label })
    }

    await pause(800)
    await click(page.getByRole('button', { name: /新對話/ }).first())
    const picker = page.getByRole('dialog', { name: '選擇分析資料' })
    await click(picker.getByRole('checkbox', { name: /orders\.csv/ }))
    await click(picker.getByRole('checkbox', { name: /customers\.csv/ }))
    await click(picker.getByRole('button', { name: '套用資料' }))
    const prompt = page.getByPlaceholder('描述你想從資料中了解什麼…')
    await click(prompt)
    await prompt.pressSequentially(QUESTION, { delay: 90 })
    await pause(500)
    await click(page.getByRole('button', { name: '送出問題' }))

    const clarification = page.getByRole('button', { name: '送出回答並重新規劃' })
    const plan = page.getByRole('button', { name: /直接執行/ })
    await waitForModel(clarification.or(plan).first(), 'planning')
    if (await clarification.isVisible()) {
      await pause(2500)
      const fieldsets = page.locator('.clarification-box fieldset')
      for (let index = 0; index < await fieldsets.count(); index++) {
        const fieldset = fieldsets.nth(index)
        const question = (await fieldset.locator('legend').innerText()).trim()
        const options = await fieldset.locator('.clarification-options label span').allInnerTexts()
        const answer = answerFor(question, options.filter(item => item !== '自行輸入'))
        console.log(`Q${index + 1}: ${question}\n  options: ${options.join(' | ')}\n  answer: ${answer.option || answer.text}`)
        if (answer.option) {
          await click(fieldset.locator('.clarification-options label').filter({ hasText: answer.option }).first())
        } else {
          const box = fieldset.getByLabel(`第 ${index + 1} 題自行輸入`)
          await click(box)
          await box.pressSequentially(answer.text, { delay: 45 })
        }
        await pause(600)
      }
      await click(clarification)
      await waitForModel(plan, 'replanning')
    } else {
      console.log('The agent planned without asking a clarification question.')
    }

    await pause(1500)
    await page.locator('.plan-card').last().evaluate(el => el.scrollIntoView({ behavior: 'smooth', block: 'start' }))
    await pause(2500)
    const tools = page.getByText(/查看工具組合/).last()
    if (await tools.isVisible()) {
      await click(tools)
      await pause(1500)
    }
    await scrollBy(320)
    await pause(2500)
    await click(plan)
    await waitForModel(page.locator('.js-plotly-plot').first(), 'execution')
    await pause(1500)
    await page.locator('.js-plotly-plot').last().evaluate(el => el.scrollIntoView({ behavior: 'smooth', block: 'center' }))
    await pause(3000)
    await page.locator('.report-link').last().evaluate(el => el.scrollIntoView({ behavior: 'smooth', block: 'end' }))
    await pause(4000)
    mark('end')
    await cdp.send('Page.stopScreencast')
    await pause(300)
  } finally {
    await browser.close()
  }
  writeFileSync(join(framesDir, 'timeline.json'), JSON.stringify(timeline, null, 1))
}

const work = mkdtempSync(join(tmpdir(), 'insight-demo-'))
const envFile = join(work, 'record.env')
process.on('SIGINT', () => { stopAll(); process.exit(130) })
try {
  // Model settings come from the project .env; the data directory and mode are overridden.
  const base = existsSync(join(root, '.env')) ? readFileSync(join(root, '.env'), 'utf8') : ''
  const kept = base.split('\n').filter(line => !/^\s*(DATA_DIR|DEMO_MODE|COLUMN_AI_SUGGESTIONS_ENABLED)\s*=/.test(line))
  writeFileSync(envFile, [...kept, 'DEMO_MODE=false', `DATA_DIR=${join(work, 'data')}`,
    'COLUMN_AI_SUGGESTIONS_ENABLED=false', ''].join('\n'), { mode: 0o600 })
  const framesDir = join(work, 'frames')
  mkdirSync(framesDir)

  const api = `http://127.0.0.1:${BACKEND_PORT}`
  const backend = start('backend', 'uv', ['run', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1',
    '--port', String(BACKEND_PORT)], { cwd: root, env: { ...process.env, INSIGHT_ENV_FILE: envFile } })
  const vite = start('frontend', 'npm', ['run', 'dev', '--', '--port', String(FRONTEND_PORT), '--strictPort'],
    { cwd: frontend, env: { ...process.env, VITE_API_TARGET: api } })
  await waitFor(backend, `${api}/api/health`)
  await waitFor(vite, `http://127.0.0.1:${FRONTEND_PORT}`)
  await seed(api)
  await record(`http://127.0.0.1:${FRONTEND_PORT}`, framesDir)

  const built = spawnSync('uv', ['run', '--with', 'pillow', 'python', join(root, 'scripts', 'demo_gif.py'),
    framesDir, output], { cwd: root, stdio: 'inherit' })
  if (built.status !== 0) throw new Error('demo_gif.py failed')
} catch (error) {
  console.error(error)
  process.exitCode = 1
} finally {
  stopAll()
  rmSync(envFile, { force: true }) // holds the model credentials
  if (process.env.KEEP_FRAMES) console.log(`Frames kept in ${work}`)
  else rmSync(work, { recursive: true, force: true })
}
