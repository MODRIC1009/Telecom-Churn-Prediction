import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  testMatch: [
    "seven.spec.ts",
    "universe.spec.ts",
    "scientist.spec.ts",
    "arena.spec.ts",
  ],
  grep: /paired panels|siting optimum|replay, undo|research ranking|Universe keyboard|Scientist Arabic|Arena Arabic|Studio keyboard/,
  workers: 1,
  projects: [
    { name: "Firefox", use: { browserName: "firefox" } },
    { name: "WebKit", use: { browserName: "webkit" } },
  ],
  use: { baseURL: "http://127.0.0.1:4186/" },
  webServer: {
    command: "node scripts/serve.cjs",
    url: "http://127.0.0.1:4186",
    reuseExistingServer: true,
    env: { PORT: "4186" },
  },
});
