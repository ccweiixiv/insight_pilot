// Regenerate the demo-mode screenshots used in README.md and README.zh-TW.md.
//
//   node scripts/capture_screenshots.mjs
//
// Starts an isolated demo-mode backend and Vite dev server (temporary data directory, no API key),
// uploads a small synthetic sales dataset, asks one question, and saves the plan and result views
// to docs/images/. Needs `uv sync` and `npm ci` in frontend/, plus a Playwright Chromium install.
import { spawn } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync, existsSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const frontend = join(root, 'frontend')
const images = join(root, 'docs', 'images')
const BACKEND_PORT = 18600
const FRONTEND_PORT = 15600
const QUESTION = '比較各地區在每個月份的營收趨勢'

// Use the browsers installed under frontend/.playwright (see README) unless told otherwise.
if (!process.env.PLAYWRIGHT_BROWSERS_PATH && existsSync(join(frontend, '.playwright'))) {
  process.env.PLAYWRIGHT_BROWSERS_PATH = join(frontend, '.playwright')
}
const { chromium } = createRequire(join(frontend, 'package.json'))('@playwright/test')

// Demo mode only recognizes columns named in the question, so the column names match QUESTION.
const revenue = {
  北區: [122.0, 122.8, 127.3, 138.1, 142.8, 144.4, 154.8, 151.1, 157.5, 173.1, 175.0, 170.6],
  中區: [93.2, 103.2, 106.5, 103.3, 119.2, 119.8, 119.9, 131.1, 123.1, 127.9, 134.8, 133.6],
  南區: [85.6, 84.3, 82.2, 86.3, 90.0, 106.4, 110.0, 102.2, 105.7, 113.3, 116.0, 113.7],
}
function salesCsv() {
  const rows = ['月份,地區,營收,訂單數']
  for (let month = 0; month < 12; month++) {
    for (const [region, values] of Object.entries(revenue)) {
      const date = `2025-${String(month + 1).padStart(2, '0')}-01`
      rows.push(`${date},${region},${values[month].toFixed(1)},${Math.trunc(values[month] * 3.2)}`)
    }
  }
  return rows.join('\n') + '\n'
}

const children = []
function start(name, command, args, options) {
  // Own process group, so stopping it also stops uv/npm's child processes.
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
    if (server.child.exited) {
      throw new Error(`${server.name} exited (code ${server.child.exitCode}):\n${server.log()}`)
    }
    try { if ((await fetch(url)).ok) return } catch { /* not up yet */ }
    await new Promise(r => setTimeout(r, 500))
  }
  throw new Error(`${server.name} did not become ready at ${url}:\n${server.log()}`)
}

async function capture(baseUrl, csvPath) {
  const browser = await chromium.launch()
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 })
    await page.goto(baseUrl)
    await page.getByRole('button', { name: /匯入第一份資料|匯入新資料/ }).first().click()
    await page.locator('input[type=file]').setInputFiles(csvPath)
    await page.getByRole('button', { name: '匯入資料' }).click()
    await page.getByText('36 筆資料').waitFor()

    await page.getByRole('button', { name: '分析對話', exact: true }).click()
    await page.getByRole('button', { name: /新對話/ }).first().click()
    const picker = page.getByRole('dialog', { name: '選擇分析資料' })
    await picker.getByRole('checkbox', { name: /sales_2025\.csv/ }).first().check()
    await picker.getByRole('button', { name: '套用資料' }).click()
    await page.getByPlaceholder('描述你想從資料中了解什麼…').fill(QUESTION)
    await page.getByRole('button', { name: '送出問題' }).click()
    await page.getByText('分析計畫', { exact: true }).waitFor()
    await page.screenshot({ path: join(images, 'demo-plan.png') })

    await page.getByRole('button', { name: /直接執行/ }).click()
    await page.locator('.js-plotly-plot').first().waitFor()
    await page.waitForTimeout(1500) // let Plotly finish its first layout
    // Taller viewport so the whole chart, axes included, fits above the prompt box.
    await page.setViewportSize({ width: 1440, height: 1060 })
    await page.locator('.report-link').first().evaluate(el => el.scrollIntoView({ block: 'end' }))
    await page.waitForTimeout(500)
    await page.screenshot({ path: join(images, 'demo-result.png') })
  } finally {
    await browser.close()
  }
}

const work = mkdtempSync(join(tmpdir(), 'insight-screenshots-'))
process.on('SIGINT', () => { stopAll(); process.exit(130) })
try {
  const csvPath = join(work, 'sales_2025.csv')
  writeFileSync(csvPath, salesCsv())
  const envFile = join(work, 'demo.env')
  writeFileSync(envFile, `DEMO_MODE=true\nDATA_DIR=${join(work, 'data')}\nCOLUMN_AI_SUGGESTIONS_ENABLED=false\n`)

  const backend = start('backend', 'uv', ['run', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1',
    '--port', String(BACKEND_PORT)], { cwd: root, env: { ...process.env, INSIGHT_ENV_FILE: envFile } })
  const vite = start('frontend', 'npm', ['run', 'dev', '--', '--port', String(FRONTEND_PORT), '--strictPort'],
    { cwd: frontend, env: { ...process.env, VITE_API_TARGET: `http://127.0.0.1:${BACKEND_PORT}` } })
  await waitFor(backend, `http://127.0.0.1:${BACKEND_PORT}/api/health`)
  await waitFor(vite, `http://127.0.0.1:${FRONTEND_PORT}`)

  await capture(`http://127.0.0.1:${FRONTEND_PORT}`, csvPath)
  console.log(`Saved ${join('docs', 'images', 'demo-plan.png')} and ${join('docs', 'images', 'demo-result.png')}`)
} catch (error) {
  console.error(error)
  process.exitCode = 1
} finally {
  stopAll()
  rmSync(work, { recursive: true, force: true })
}
