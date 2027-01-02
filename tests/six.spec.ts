import { test, expect } from "@playwright/test";
import { spatial, arena, experiment, forecast } from "../lib/research6";
import { codes } from "../lib/catalog";
test("outages and recovery respect area demand", () => {
  for (const code of codes) {
    const a = spatial(code, 2020, 100, 4, 5);
    expect(a.before).toBeGreaterThanOrEqual(a.impaired - 0.0001);
    expect(a.after).toBeGreaterThanOrEqual(a.impaired);
    expect(a.after).toBeLessThanOrEqual(a.load + 0.0001);
    expect(a.nodes.length).toBe(new Set(a.nodes).size);
    expect(a.pop).toBeGreaterThan(0);
  }
});
test("zero credits makes all policies coincide", () => {
  const rows = arena(0, 6, 20, 1);
  expect(new Set(rows.map((r) => r.net)).size).toBe(1);
  expect(rows.every((x) => x.spent === 0)).toBe(true);
});
test("uncertainty intervals and multiple testing", () => {
  const e = experiment(1000, 100, 1000, 100, 5);
  expect(e.prob).toBeCloseTo(1);
  expect(e.win).toBeCloseTo(0.5, 1);
  expect(e.lo).toBeLessThan(0);
  expect(e.hi).toBeGreaterThan(0);
  expect(
    forecast(32, 29, 6, 4, 85, 2, 1, 20).bands.every(
      ([a, b, c]) => a <= b && b <= c,
    ),
  ).toBeTruthy();
});
test("compare survival and conformal coverage", async ({ page }) => {
  await page.goto("/#neural");
  await expect(page.locator(".six")).toContainText("FT-Transformer");
  await page.getByLabel("Target coverage %").press("End");
  await expect(page.locator(".six")).toContainText("99");
  await page.getByLabel("Month", { exact: true }).press("End");
});
test("simulate a network interruption and switch views", async ({ page }) => {
  await page.goto("/#terrain");
  await page.getByRole("button", { name: "2D", exact: true }).click();
  await page.getByLabel("Outages", { exact: true }).press("End");
  await expect(page.locator(".world6 rect")).toHaveCount(576);
  await page.getByLabel("Market", { exact: true }).selectOption("OMN");
  await expect(page.locator(".six")).toContainText("Muscat");
});
test("CSV audit checks a copied label", async ({ page }) => {
  await page.goto("/#drift");
  const csv = [
    "cohort,risk,shadow,outcome,copy",
    ...Array.from({ length: 80 }, (_, i) =>
      [i < 40 ? "A" : "B", 0.2, 0.4, i % 2, i % 2].join(","),
    ),
  ].join("\n");
  await page
    .getByLabel("Drift CSV")
    .setInputFiles({
      name: "scores.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(csv),
    });
  await expect(page.locator(".six")).toContainText("Possible leakage");
});
test("copilot evidence retrieval and local query", async ({ page }) => {
  await page.goto("/#copilot");
  await page
    .getByLabel("Question", { exact: true })
    .fill("conformal prediction");
  await page.getByRole("button", { name: "Calculate", exact: true }).click();
  await expect(page.locator(".panel5")).toContainText("conformal");
  await page.locator(".five summary").first().click();
  await page
    .getByLabel("Assistant CSV")
    .setInputFiles({
      name: "test.csv",
      mimeType: "text/csv",
      buffer: Buffer.from("fee,days\n15,1\n32,5"),
    });
  await page.getByLabel("CSV query").fill("sum fee");
  await page.getByText("Run locally", { exact: true }).click();
  await expect(page.locator(".five output")).toContainText("47");
});
test("mobile research routes fit Arabic layout", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 820 });
  await page.goto("/#strategy");
  await page.getByRole("button", { name: "العربية" }).click();
  for (const id of [
    "strategy",
    "privacy",
    "policy",
    "tests",
    "neural",
    "drift",
    "terrain",
  ]) {
    await page.goto("/#" + id);
    await page
      .locator('nav [aria-current][href="#' + id + '"]')
      .waitFor({ state: "attached" });
    await page.locator(".six .card").first().waitFor();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
      id,
    ).toBeLessThanOrEqual(375);
  }
});
