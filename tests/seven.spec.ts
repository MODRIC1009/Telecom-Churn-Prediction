import { test, expect } from "@playwright/test";
import { economy, graph, replay } from "../lib/engine7";
import { compareLocal } from "../lib/local7";
import fc from "fast-check";
import { AxeBuilder } from "@axe-core/playwright";
import { codes } from "../lib/catalog";
test("market flows conserve customers and cash", () => {
  fc.assert(
    fc.property(
      fc.integer({ min: 1, max: 99 }),
      fc.integer({ min: 0, max: 40 }),
      fc.constantFrom(...codes),
      (seed, discount, c) => {
        const a = economy(c, [discount, 7, 4, 3, 12, seed, 1]);
        return a.every(
          (r, i) =>
            r.reduce((s, v) => s + v.n, 0) === 3000 &&
            r.every(
              (v, j) =>
                Number.isFinite(v.profit) &&
                v.n >= 0 &&
                (!i ||
                  a[i - 1][j].n +
                    r.reduce((s, w) => s + w.moves[j], 0) -
                    v.moves.reduce((s, n) => s + n, 0) ===
                    v.n),
            ),
        );
      },
    ),
    { seed: 3, numRuns: 8 },
  );
});
test("graph and stream invariants", () => {
  const a = graph(33, 9, 0, 3);
  expect(a.nodes.reduce((s, n) => s + n.central, 0)).toBeCloseTo(1);
  expect(a.nodes.filter((n) => n.exit >= 0)).toHaveLength(1);
  expect(replay(500, 300, true)).toEqual(replay(500, 300, true));
  expect(replay(500, 300, true).weights).not.toEqual(
    replay(500, 300, false).weights,
  );
});
test("comparison rejects direct target copies", () => {
  const sample = Array.from({ length: 200 }, (_, i) => ({
    fee: i % 31,
    target: i % 2,
    copy: i % 2,
  }));
  expect(compareLocal(sample, ["fee", "copy"], "target").features).toEqual([
    "fee",
  ]);
});
test("replay, undo and compare pricing", async ({ page, browserName }) => {
  await page.goto("/#economy");
  const value = page.getByLabel("Tide price cut %");
  await page.emulateMedia({ reducedMotion: "reduce" });
  const metric = page.locator(".stat5 b").nth(2);
  await page.evaluate(() => document.fonts.ready.then(() => true));
  const original = await metric.innerText();
  const before =
    browserName === "chromium"
      ? await metric.screenshot({ animations: "disabled" })
      : null;
  await value.press("Home");
  await expect(page.locator(".stat5 b").nth(2)).toHaveText("0");
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await expect(value).toHaveValue("20");
  await expect(metric).toHaveText(original);
  if (before)
    expect(
      (await metric.screenshot({ animations: "disabled" })).equals(before),
    ).toBe(true);
  await page.getByRole("button", { name: "Redo", exact: true }).click();
  await expect(value).toHaveValue("0");
});
test("Parquet and Arrow local round trips", async ({ page }) => {
  test.setTimeout(90000);
  await page.goto("/#query");
  await page.getByText("Load world panel").click();
  await expect(page.locator(".seven textarea")).toBeVisible({ timeout: 45000 });
  await expect(page.locator(".seven .sheet5 tbody tr")).toHaveCount(12);
  for (const name of ["Parquet", "Arrow IPC"]) {
    const download = page.waitForEvent("download", { timeout: 15000 });
    await page.getByRole("button", { name, exact: true }).click();
    const file = await download;
    await page.getByLabel("Import table").setInputFiles(
      await file.path().then(async (path) => ({
        name: file.suggestedFilename(),
        mimeType: "application/octet-stream",
        buffer: await require("node:fs/promises").readFile(path),
      })),
    );
    await expect(page.locator(".seven .stat5")).toContainText("12 × 2", {
      timeout: 15000,
    });
    await expect(page.locator(".seven .sheet5 tbody tr")).toHaveCount(12);
  }
  await page.getByLabel("SQL", { exact: true }).fill("DELETE FROM sample");
  await page.getByText("Run SQL", { exact: true }).click();
  await expect(page.locator(".seven [role=status]")).toContainText("SELECT");
});
test("local data comparison and slides", async ({ page }) => {
  test.setTimeout(60000);
  await page.goto("/#query");
  const csv = [
    "fee,months,outcome",
    ...Array.from({ length: 300 }, (_, i) =>
      [i % 24, i % 50, i % 3 ? 1 : 0].join(","),
    ),
  ].join("\n");
  await page.getByLabel("Import table").setInputFiles({
    name: "batch.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(csv),
  });
  await page.getByText("Compare local models").click({ timeout: 40000 });
  await page.getByText("Fit and compare").click();
  await expect(page.locator(".seven")).toContainText("Logistic · Brier");
  const d = page.waitForEvent("download");
  await page.getByText(/PowerPoint · 30/).click();
  expect((await d).suggestedFilename()).toMatch(/pptx$/);
});
test("paired panels sync market", async ({ page }) => {
  await page.goto("/#workspace");
  await page.getByLabel("Market", { exact: true }).selectOption("OMN");
  await expect(
    page
      .frameLocator('iframe[title="right panel"]')
      .getByLabel("Market", { exact: true }),
  ).toHaveValue("OMN", { timeout: 15000 });
  await page.getByText("Swap panes").click();
  await expect(page.getByLabel("left", { exact: true })).toHaveValue(
    "placement",
  );
});
test("siting optimum and global selection", async ({ page }) => {
  await page.goto("/#placement");
  await page.getByLabel("Site budget").selectOption("4");
  await expect(page.locator(".graph7 circle")).toHaveCount(24);
  await page.goto("/#world");
  await page.getByLabel("Benchmark year").press("Home");
  await expect(page.locator(".seven")).toContainText("2000");
});
test("research ranking and playback", async ({ page }) => {
  await page.goto("/#papers");
  await expect(page.locator(".seven")).toContainText("Graph attention");
  await page.goto("/#stream");
  await page.getByRole("button", { name: "Trigger outage" }).click();
  await expect(page.locator(".seven [role=status]")).toContainText("Active");
  await page.goto("/#graph");
  await expect(page.locator(".seven circle")).toHaveCount(72);
});
test("keyboard and accessibility scan of pricing controls", async ({
  page,
}) => {
  await page.goto("/#economy");
  await page.locator(".seven h2").first().waitFor();
  const issues = await new AxeBuilder({ page })
    .include(".seven")
    .withRules([
      "button-name",
      "select-name",
      "label",
      "link-name",
      "aria-valid-attr-value",
      "aria-allowed-attr",
    ])
    .analyze();
  expect(issues.violations.map((v) => v.id)).toEqual([]);
});
test("new workspaces fit Arabic mobile", async ({ page }) => {
  test.setTimeout(75000);
  await page.setViewportSize({ width: 375, height: 820 });
  await page.goto("/#world");
  await page.getByRole("button", { name: "العربية" }).click();
  for (const id of [
    "economy",
    "world",
    "graph",
    "stream",
    "workspace",
    "query",
    "papers",
    "placement",
    "command",
  ]) {
    await page.goto("/#" + id);
    await page
      .locator("nav [aria-current][href='#" + id + "']")
      .waitFor({ state: "attached" });
    await page.locator(".seven .card,.orb7").first().waitFor();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
      id,
    ).toBeLessThanOrEqual(375);
  }
});
