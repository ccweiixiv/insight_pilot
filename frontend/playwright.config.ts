import { defineConfig, devices } from '@playwright/test'
import { resolve } from 'node:path'

export default defineConfig({
  testDir: './e2e',
  testIgnore: '**/multi.spec.ts',
  timeout: 30_000,
  use: { baseURL: 'http://127.0.0.1:15173', ...devices['Desktop Chrome'] },
  webServer: [
    {
      command: 'uv run uvicorn backend.app:app --host 127.0.0.1 --port 18000',
      cwd: '..',
      url: 'http://127.0.0.1:18000/api/health',
      reuseExistingServer: false,
      env: { INSIGHT_ENV_FILE: resolve('e2e/test.env') },
    },
    {
      command: 'npm run dev -- --port 15173',
      cwd: '.',
      url: 'http://127.0.0.1:15173',
      reuseExistingServer: false,
      env: { VITE_API_TARGET: 'http://127.0.0.1:18000' },
    },
  ],
})
