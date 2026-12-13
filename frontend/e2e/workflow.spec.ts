import { expect, test, type Page } from '@playwright/test'

async function beginAnalysis(page: Page, name: string) {
  await page.getByRole('button', {name: '分析對話', exact: true}).click()
  await page.getByRole('button', {name: /新對話/}).first().click()
  const picker = page.getByRole('dialog', {name: '選擇分析資料'})
  await picker.getByRole('checkbox', {name: new RegExp(name)}).first().check()
  await picker.getByRole('button', {name: '套用資料'}).click()
}
async function archiveCurrent(page: Page) {
  await page.getByRole('button', {name: '資料管理', exact: true}).click()
  page.once('dialog', dialog => dialog.accept())
  await page.getByRole('button', {name: '封存資料'}).click()
}

test('mode badge refreshes when backend mode changes', async ({ page }) => {
  let demoMode = true
  await page.route('**/api/health', route => route.fulfill({
    contentType: 'application/json',
    body: JSON.stringify({ ok: true, demo_mode: demoMode, llm_configured: true }),
  }))
  await page.goto('/')
  await expect(page.getByText('示範模式').first()).toBeVisible()
  demoMode = false
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await expect(page.getByText(/^真實 Agent ·/)).toBeVisible()
})

test('upload, revise plan, confirm, render and export', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: /匯入第一份資料|匯入新資料/ }).first().click()
  await page.locator('input[type=file]').setInputFiles({
    name: 'playwright-sales.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('date,category,revenue\n2025-01-01,A,10\n2025-01-20,A,20\n2025-02-02,B,30\n'),
  })
  await page.getByRole('button', { name: '匯入資料' }).click()
  await expect(page.getByText('3 筆資料')).toBeVisible()
  await beginAnalysis(page, 'playwright-sales.csv')
  await page.getByPlaceholder('描述你想從資料中了解什麼…').fill('每月營收趨勢')
  await page.getByRole('button', { name: '送出問題' }).click()
  await expect(page.getByText('分析計畫', { exact: true })).toBeVisible()
  await expect(page.getByText('要回答的問題', { exact: true })).toBeVisible()
  await expect(page.getByText('呈現方式', { exact: true })).toBeVisible()
  await expect(page.locator('.js-plotly-plot')).toHaveCount(0)
  await page.getByRole('button', { name: '修改計畫' }).click()
  await page.getByPlaceholder('例如：改成平均值，只看前 10 名').fill('保留月度趨勢')
  await page.getByRole('button', { name: /送出修改/ }).click()
  await expect(page.getByText('分析計畫', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: /直接執行/ }).click()
  await expect(page.getByText('圖表資料 2 筆')).toBeVisible()
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: /下載 HTML 報告/ }).click()
  expect((await download).suggestedFilename()).toBe('insight-report.html')
  await page.reload()
  await expect(page.getByText('圖表資料 2 筆')).toBeVisible()
  await page.screenshot({ path: 'test-results/workflow.png', fullPage: true })
  await archiveCurrent(page)
})

test('correlation request shows one full numeric heatmap', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: /匯入第一份資料|匯入新資料/ }).first().click()
  await page.locator('input[type=file]').setInputFiles({
    name: 'playwright-correlation.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('A,B,C,label\n1,2,4,x\n2,4,3,y\n3,6,2,z\n4,8,1,w\n'),
  })
  await page.getByRole('button', { name: '匯入資料' }).click()
  await beginAnalysis(page, 'playwright-correlation.csv')
  await page.getByPlaceholder('描述你想從資料中了解什麼…').fill('交叉比較出欄位之間的正/負相關性')
  await page.getByRole('button', { name: '送出問題' }).click()
  await expect(page.getByText('1 張圖表')).toBeVisible()
  await expect(page.getByText('A、B、C → Pearson 相關係數')).toBeVisible()
  await page.getByRole('button', { name: /直接執行/ }).click()
  await expect(page.getByText('3 個數值欄位')).toBeVisible()
  await expect(page.locator('.js-plotly-plot')).toBeVisible()
})

test('two grouping columns produce a pivot heatmap', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: /匯入第一份資料|匯入新資料/ }).first().click()
  await page.locator('input[type=file]').setInputFiles({
    name: 'playwright-pivot.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('月份,產品,營收\n一月,A,10\n一月,B,20\n二月,A,30\n二月,B,40\n'),
  })
  await page.getByRole('button', { name: '匯入資料' }).click()
  await expect(page.getByLabel('營收 分析角色')).toHaveValue('measure')
  await beginAnalysis(page, 'playwright-pivot.csv')
  await page.getByPlaceholder('描述你想從資料中了解什麼…').fill('月份與產品的營收交叉表')
  await page.getByRole('button', { name: '送出問題' }).click()
  await expect(page.getByText('月份 × 產品 → 營收 · sum')).toBeVisible()
  await page.getByRole('button', { name: /直接執行/ }).click()
  await expect(page.locator('.js-plotly-plot')).toBeVisible()
})

test('missing analysis capability explains failure without offering execution', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: /匯入第一份資料|匯入新資料/ }).first().click()
  await page.locator('input[type=file]').setInputFiles({
    name: 'playwright-forecast.csv', mimeType: 'text/csv',
    buffer: Buffer.from('category,revenue\nA,10\nB,20\n'),
  })
  await page.getByRole('button', { name: '匯入資料' }).click()
  await beginAnalysis(page, 'playwright-forecast.csv')
  await page.getByPlaceholder('描述你想從資料中了解什麼…').fill('預測營收')
  await page.getByRole('button', { name: '送出問題' }).click()
  await expect(page.locator('.error-card')).toContainText('工具能力不足')
  await expect(page.locator('.error-card')).toContainText('forecast')
  await expect(page.getByRole('button', { name: /直接執行/ })).toHaveCount(0)
  await expect(page.locator('.js-plotly-plot')).toHaveCount(0)
  await page.reload()
  await expect(page.locator('.error-card')).toContainText('工具能力不足')
  await archiveCurrent(page)
})

test('distribution overview selects three candidates and explains its coverage', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: /匯入第一份資料|匯入新資料/ }).first().click()
  await page.locator('input[type=file]').setInputFiles({
    name: 'playwright-distributions.csv', mimeType: 'text/csv',
    buffer: Buffer.from('Survived,Pclass,Sex,Age,Fare,Cabin,Embarked\n0,3,male,20,10,,S\n1,1,female,30,30,C1,C\n1,2,female,40,20,,S\n0,3,male,50,100,,\n'),
  })
  await page.getByRole('button', { name: '匯入資料' }).click()
  await beginAnalysis(page, 'playwright-distributions.csv')
  await page.getByPlaceholder('描述你想從資料中了解什麼…').fill('這份資料有哪些值得注意的分布？')
  await page.getByRole('button', { name: '送出問題' }).click()
  await expect(page.getByText('3 張圖表', { exact: true })).toBeVisible()
  await expect(page.locator('.plan-context')).toContainText('尚未分析的候選問題')
  await expect(page.locator('.error-card')).toHaveCount(0)
  await expect(page.locator('.js-plotly-plot')).toHaveCount(0)
  await page.getByRole('button', { name: /直接執行/ }).click()
  await expect(page.locator('.js-plotly-plot')).toHaveCount(3)
  await expect(page.locator('.limitations')).toContainText('尚未分析的候選問題')
  await archiveCurrent(page)
})
