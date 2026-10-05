import { expect, test } from '@playwright/test'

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
  await expect(page.getByText('真實 Agent 模式')).toBeVisible()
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
  await page.getByPlaceholder('描述你想從資料中了解什麼…').fill('每月營收趨勢')
  await page.getByRole('button', { name: '送出問題' }).click()
  await expect(page.getByText('分析計畫', { exact: true })).toBeVisible()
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
  page.once('dialog', dialog => dialog.accept())
  await page.getByRole('button', { name: /刪除資料/ }).click()
})
