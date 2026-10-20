import { defineConfig, devices } from '@playwright/test'
import { resolve } from 'node:path'

export default defineConfig({
  testDir: './e2e',
  testMatch: '**/multi.spec.ts',
  workers: 1,
  timeout: 30000,
  use: {baseURL: 'http://127.0.0.1:15174', ...devices['Desktop Chrome']},
  webServer: [
    {command: 'uv run uvicorn tests.e2e_server:app --host 127.0.0.1 --port 18001', cwd: '..',
      url: 'http://127.0.0.1:18001/api/health', reuseExistingServer: false,
      env: {INSIGHT_ENV_FILE: resolve('e2e/multi.env')}},
    {command: 'npm run dev -- --port 15174', cwd: '.', url: 'http://127.0.0.1:15174', reuseExistingServer: false,
      env: {VITE_API_TARGET: 'http://127.0.0.1:18001'}},
  ],
})
