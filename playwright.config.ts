const url =
  process.env.GULF_PAGES === "1"
    ? "http://127.0.0.1:4184/Telecom-Churn-Prediction/"
    : "http://127.0.0.1:4183/";
import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  testMatch: "**/*.spec.ts",
  workers: 1,
  use: {
    launchOptions: { executablePath: process.env.GULF_CHROMIUM },
    baseURL: url,
  },
  webServer: {
    command: "node scripts/serve.cjs",
    url: url,
    reuseExistingServer: true,
  },
});
