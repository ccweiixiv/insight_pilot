import { expect, test } from '@playwright/test'

test('composed plan shows dependencies and preserves failed step review after reload', async ({ page }) => {
  const dataset = {id: 'composed-data', name: 'quality.csv', rows: 4, sheet: null, preview: [], columns: [
    {name: 'Type', dtype: 'text', role: 'category', missing: 0, unique: 2, sample: ['A', 'B']},
  ]}
  const run = {
    id: 'composed-run', session_id: 'composed-session', prompt: '各類別各不良比率',
    display_prompt: '各類別各不良比率', root_prompt: '各類別各不良比率', revisions: [],
    status: 'awaiting_confirmation', result: null, error: null as string | null,
    execution_report: [] as object[],
    plan: {
      goal: '各類別各不良比率', clarification: null, steps: ['計算每組總筆數'],
      intent: {goal: '各類別各不良比率', requirements: [{id: 'r1', question: '各類別各不良比率'}], assumptions: [], data_limitations: []},
      charts: [{title: '不良比例', chart_type: 'bar', x: 'Type', y: 'rate', series: 'indicator',
        aggregation: 'none', transform: 'none', filters: [], rationale: '共用分母'}],
      workflow: {
        workflow_version: 2,
        explanation: '以原始組內筆數作為共用分母',
        steps: [{id: 'totals', tool: 'group_count', inputs: ['source'], parameters: {by: ['Type'], output: 'total'}, purpose: '計算每組總筆數'}],
        outputs: [{source: 'totals', title: '不良比例', requirement_ids: ['r1']}],
      },
      workflow_review: {approved: true, reason: '計畫已保留需求分組'},
    },
  }
  await page.addInitScript(() => {
    localStorage.setItem('insight-dataset', 'composed-data')
    localStorage.setItem('insight-session', 'composed-session')
    localStorage.setItem('insight-view', 'analysis')
  })
  await page.route('**/api/health', route => route.fulfill({json: {demo_mode: false, llm_configured: true}}))
  await page.route('**/api/datasets', route => route.fulfill({json: [dataset]}))
  await page.route('**/api/sessions', route => route.fulfill({json: [{id: 'composed-session', title: '各類別各不良比率', dataset_ids: [dataset.id]}]}))
  await page.route('**/api/sessions/composed-session', route => route.fulfill({
    json: {id: 'composed-session', dataset_id: dataset.id, dataset_ids: [dataset.id], datasets: [dataset], runs: [run]},
  }))
  await page.route('**/api/runs/composed-run/confirm', async route => {
    expect(route.request().postDataJSON()).toEqual({approved: true})
    run.status = 'running'
    await route.fulfill({json: run})
  })
  await page.route('**/api/runs/composed-run/events', async route => {
    run.status = 'failed'
    run.error = 'Agent 未確認分母，請修改需求並重新確認計畫'
    run.execution_report = [{step_id: 'totals', tool: 'group_count', status: 'failed', summary: {rows: 2},
      review: {approved: false, reason: '結果需要確認缺值母體'}, error: run.error}]
    await route.fulfill({contentType: 'text/event-stream', body: `event: run\ndata: ${JSON.stringify(run)}\n\n`})
  })
  await page.goto('/')
  await expect(page.getByText('以原始組內筆數作為共用分母')).toBeVisible()
  await expect(page.getByText('計畫檢查：計畫已保留需求分組')).toBeVisible()
  await page.getByText('查看工具組合（1 步）').click()
  await expect(page.getByText(/group_count ← source/)).toBeVisible()
  await expect(page.getByText('計算與檢查紀錄')).toHaveCount(0)
  await page.getByRole('button', {name: /直接執行/}).click()
  await expect(page.getByText('totals · 已停止')).toBeVisible()
  await expect(page.getByText('結果需要確認缺值母體')).toBeVisible()
  await page.reload()
  await expect(page.getByText('結果需要確認缺值母體')).toBeVisible()
  await expect(page.locator('.js-plotly-plot')).toHaveCount(0)
})
