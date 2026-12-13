import { expect, test } from '@playwright/test'

test('late background events and session loads do not replace the current conversation', async ({page}) => {
  const dataset = {id: 'd', name: 'shared.csv', version: 1, description: '', archived: false, rows: 2, columns: [], preview: [], sheet: null}
  const run = {id: 'a-run', session_id: 'a', prompt: 'A 的問題', display_prompt: 'A 的問題', status: 'planning', plan: null, result: null, error: null as string | null}
  const a = {id: 'a', dataset_id: 'd', dataset_ids: ['d'], datasets: [dataset], runs: [run]}
  const b = {id: 'b', dataset_id: 'd', dataset_ids: ['d'], datasets: [dataset], runs: []}
  let releaseEvent!: () => void, releaseLoad!: () => void
  const eventGate = new Promise<void>(resolve => { releaseEvent = resolve })
  const loadGate = new Promise<void>(resolve => { releaseLoad = resolve })
  let holdA = false
  await page.addInitScript(() => {localStorage.setItem('insight-view', 'analysis'); if (!localStorage.getItem('insight-session')) localStorage.setItem('insight-session', 'a')})
  await page.route('**/api/health', route => route.fulfill({json: {demo_mode: true, llm_configured: false, column_ai_suggestions: false}}))
  await page.route('**/api/datasets', route => route.fulfill({json: [dataset]}))
  await page.route('**/api/sessions', route => route.fulfill({json: [{id: 'a', title: '對話 A', dataset_ids: ['d']}, {id: 'b', title: '對話 B', dataset_ids: ['d']}]}))
  await page.route('**/api/sessions/a', async route => {if (holdA) await loadGate; await route.fulfill({json: a})})
  await page.route('**/api/sessions/b', route => route.fulfill({json: b}))
  await page.route('**/api/runs/a-run/events', async route => {
    await eventGate
    run.status = 'failed'; run.error = '只屬於 A 的錯誤'
    await route.fulfill({contentType: 'text/event-stream', body: `event: run\ndata: ${JSON.stringify(run)}\n\n`})
  })
  await page.goto('/')
  await expect(page.locator('.conversation-sources h1')).toHaveText('對話 A')
  await page.getByRole('button', {name: /對話 B/}).click()
  await expect(page.locator('.conversation-sources h1')).toHaveText('對話 B')
  releaseEvent()
  await page.getByPlaceholder('描述你想從資料中了解什麼…').fill('B 的問題')
  await expect(page.getByRole('button', {name: '送出問題'})).toBeEnabled()
  await expect(page.locator('.run-block')).toHaveCount(0)
  await expect(page.getByText('只屬於 A 的錯誤')).toHaveCount(0)
  await page.getByRole('button', {name: /對話 A/}).click()
  await expect(page.getByText('只屬於 A 的錯誤')).toBeVisible()
  await page.getByRole('button', {name: /對話 B/}).click()
  await expect(page.locator('.conversation-sources h1')).toHaveText('對話 B')
  holdA = true
  await page.getByRole('button', {name: /對話 A/}).click()
  await page.getByRole('button', {name: /對話 B/}).click()
  await expect(page.locator('.conversation-sources h1')).toHaveText('對話 B')
  releaseLoad()
  await page.reload()
  await expect(page.locator('.conversation-sources h1')).toHaveText('對話 B')
  await expect(page.locator('.run-block')).toHaveCount(0)
})

test('old planning failure is readable and can retry the original question', async ({page}) => {
  const dataset = {id: 'd', name: 'ai4i2020.csv', version: 3, description: '', archived: false,
    rows: 10000, columns: [], preview: [], sheet: null}
  const old = {id: 'failed-run', session_id: 's', prompt: '從數據分析各種失敗的原因造成的原因為何',
    root_prompt: '從數據分析各種失敗的原因造成的原因為何', display_prompt: '從數據分析各種失敗的原因造成的原因為何',
    revisions: [], status: 'failed', plan: null, result: null,
    error: '模型輸出格式無效：JoinParams 1 validation error For further information visit https://errors.pydantic.dev/2.13/v/value_error'}
  const session = {id: 's', dataset_id: 'd', dataset_ids: ['d'], datasets: [dataset], runs: [old]}
  await page.addInitScript(() => {localStorage.setItem('insight-view', 'analysis'); localStorage.setItem('insight-session', 's')})
  await page.route('**/api/health', route => route.fulfill({json: {demo_mode: false, llm_configured: true}}))
  await page.route('**/api/datasets', route => route.fulfill({json: [dataset]}))
  await page.route('**/api/sessions', route => route.fulfill({json: [{id: 's', title: old.prompt, dataset_ids: ['d']}]}))
  await page.route('**/api/sessions/s', route => route.fulfill({json: session}))
  await page.route('**/api/runs/failed-run/revise', async route => {
    expect(route.request().postDataJSON().instructions).toContain('依原始分析問題與已確認條件重新規劃')
    const next = {...old, id: 'new-run', status: 'planning', error: null, revisions: ['依原問題重新規劃']}
    session.runs.push(next)
    await route.fulfill({json: next})
  })
  await page.route('**/api/runs/new-run/events', route => route.fulfill({
    contentType: 'text/event-stream', body: `event: run\ndata: ${JSON.stringify({...old, id: 'new-run', status: 'failed', error: '需進一步釐清'})}\n\n`,
  }))
  await page.goto('/')
  await expect(page.locator('.error-card')).toContainText('合併步驟缺少關聯欄位')
  await expect(page.getByText('pydantic.dev')).toHaveCount(0)
  await page.getByRole('button', {name: '以原問題重新規劃'}).click()
  await expect(page.locator('.run-block')).toHaveCount(2)
  await expect(page.locator('.run-block').first()).toContainText('分析計畫未通過驗證')
})

test('clarification stacks multiple questions and preserves custom input while switching', async ({page}) => {
  const dataset = {id: 'd', name: 'quarters.csv', version: 1, description: '', archived: false,
    rows: 2, columns: [], preview: [], sheet: null}
  const run = {id: 'clarify-run', session_id: 's', prompt: '比較每季數值', root_prompt: '比較每季數值',
    display_prompt: '比較每季數值', revisions: [], status: 'needs_clarification', plan: null, result: null,
    error: '2025Q1 代表會計季還是曆年季？\n缺值如何處理？', clarification_options: [],
    clarification_questions: [
      {question: '2025Q1 代表會計季還是曆年季？', options: ['會計季', '曆年季']},
      {question: '缺值如何處理？', options: ['排除缺值', '缺值視為零']},
    ]}
  const session = {id: 's', dataset_id: 'd', dataset_ids: ['d'], datasets: [dataset], runs: [run]}
  let submitted = ''
  await page.addInitScript(() => {localStorage.setItem('insight-view', 'analysis'); localStorage.setItem('insight-session', 's')})
  await page.route('**/api/health', route => route.fulfill({json: {demo_mode: false, llm_configured: true}}))
  await page.route('**/api/datasets', route => route.fulfill({json: [dataset]}))
  await page.route('**/api/sessions', route => route.fulfill({json: [{id: 's', title: run.prompt, dataset_ids: ['d']}]}))
  await page.route('**/api/sessions/s', route => route.fulfill({json: session}))
  await page.route('**/api/runs/clarify-run/revise', async route => {
    submitted = route.request().postDataJSON().instructions
    await route.fulfill({json: {...run, id: 'next-run', status: 'planning', error: null,
      clarification_options: [], revisions: [submitted], display_prompt: `修改要求：${submitted}`}})
  })
  await page.route('**/api/runs/next-run/events', route => route.fulfill({
    contentType: 'text/event-stream', body: '',
  }))

  await page.goto('/')
  const questionCards = page.locator('.clarification-questions fieldset')
  await expect(questionCards).toHaveCount(2)
  // Measure both cards in one frame: the conversation smooth-scrolls on load, so two separate
  // boundingBox() calls can straddle the scroll and compare positions from different offsets.
  const [first, second] = await questionCards.evaluateAll(cards =>
    cards.map(card => card.getBoundingClientRect()).map(({top, bottom}) => ({top, bottom})))
  expect(second.top).toBeGreaterThan(first.bottom)
  const custom = page.getByLabel('第 1 題自行輸入')
  await custom.fill('公司的4-4-5會計季')
  await page.getByRole('radiogroup', {name: '第 1 題選項'}).getByLabel('會計季', {exact: true}).check()
  await page.getByRole('radiogroup', {name: '第 1 題選項'}).getByLabel('自行輸入', {exact: true}).check()
  await expect(custom).toHaveValue('公司的4-4-5會計季')
  await page.getByRole('radiogroup', {name: '第 2 題選項'}).getByLabel('排除缺值', {exact: true}).check()
  await page.getByRole('button', {name: '送出回答並重新規劃'}).click()
  expect(submitted).toContain('回答：公司的4-4-5會計季')
  expect(submitted).toContain('回答：排除缺值')
})

test('operation-specific contracts render without blanking the conversation', async ({page}) => {
  const dataset = {id: 'd', name: 'sales.csv', version: 1, description: '', archived: false,
    rows: 2, columns: [], preview: [], sheet: null}
  const plan = {
    goal: '按類別加總營收', steps: ['按類別彙總營收'], charts: [], clarification: null,
    sources: [dataset], attempts: [], workflow: null, workflow_review: null,
    intent: {goal: '按類別加總營收', selection_mode: 'all', requirements: [], assumptions: [],
      data_limitations: [], contracts: [{id: 'sales', question: '按類別加總營收',
        operation: 'aggregate', source: 'source', source_quote: '按類別加總營收', population: [],
        missing_policy: 'exclude', group_by: ['category'], measures: ['revenue'], aggregation: 'sum',
        binning: null, date_column: null, date_grain: null, transform: 'none', share_within: [],
        top_n: null, ranking_quote: null, presentation: null, presentation_quote: null}]},
  }
  const run = {id: 'planned', session_id: 's', prompt: plan.goal, root_prompt: plan.goal,
    display_prompt: plan.goal, revisions: [], status: 'awaiting_confirmation', plan, result: null,
    error: null, execution_report: []}
  const session = {id: 's', dataset_id: 'd', dataset_ids: ['d'], datasets: [dataset], runs: [run]}
  const pageErrors: string[] = []
  page.on('pageerror', error => pageErrors.push(error.message))
  await page.addInitScript(() => {localStorage.setItem('insight-view', 'analysis'); localStorage.setItem('insight-session', 's')})
  await page.route('**/api/health', route => route.fulfill({json: {demo_mode: false, llm_configured: true, llm_backend: 'codex'}}))
  await page.route('**/api/datasets', route => route.fulfill({json: [dataset]}))
  await page.route('**/api/sessions', route => route.fulfill({json: [{id: 's', title: plan.goal, dataset_ids: ['d']}]}))
  await page.route('**/api/sessions/s', route => route.fulfill({json: session}))
  await page.goto('/')
  await expect(page.locator('.conversation-sources h1')).toHaveText(plan.goal)
  await expect(page.locator('.plan-context')).toContainText('數值條件：revenue')
  await expect(page.locator('.plan-context')).toContainText('分組：category')
  expect(pageErrors).toEqual([])
})

test('deleting a conversation requires confirmation and keeps its dataset', async ({page}) => {
  const dataset = {id: 'd', name: 'sales.csv', version: 1, description: '', archived: false,
    rows: 2, columns: [], preview: [], sheet: null}
  const session = {id: 's', dataset_id: 'd', dataset_ids: ['d'], datasets: [dataset], runs: []}
  let sessions = [{id: 's', title: '可刪除對話', dataset_ids: ['d']}]
  let deleted = false
  await page.addInitScript(() => {localStorage.setItem('insight-view', 'analysis'); localStorage.setItem('insight-session', 's')})
  await page.route('**/api/health', route => route.fulfill({json: {demo_mode: true, llm_configured: false}}))
  await page.route('**/api/datasets', route => route.fulfill({json: [dataset]}))
  await page.route('**/api/sessions', route => route.fulfill({json: sessions}))
  await page.route('**/api/sessions/s', async route => {
    if (route.request().method() === 'DELETE') {
      deleted = true
      sessions = []
      await route.fulfill({json: {deleted: true}})
      return
    }
    await route.fulfill({json: session})
  })
  page.once('dialog', async dialog => {
    expect(dialog.message()).toContain('無法復原')
    await dialog.accept()
  })

  await page.goto('/')
  await expect(page.locator('.conversation-sources h1')).toHaveText('可刪除對話')
  await page.getByRole('button', {name: '刪除對話', exact: true}).click()

  expect(deleted).toBe(true)
  await expect(page.getByRole('heading', {name: '開始新的分析'})).toBeVisible()
  await expect(page.getByText('對話已永久刪除；資料集仍保留。')).toBeVisible()
  await expect(page.getByRole('button', {name: /可刪除對話/})).toHaveCount(0)
})
