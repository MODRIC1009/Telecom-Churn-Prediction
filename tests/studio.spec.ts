import { test, expect } from "@playwright/test";
import { simulate, policy, outlook } from "../lib/simulation";
import study from "../lib/frontier.json";
import { example } from "../lib/score";
test("grouped evaluation accounts for every held out prediction", () => {
  for (const m of study.table) {
    expect(m.bins.reduce((s, v) => s + v, 0)).toBe(study.n);
    expect(m.events.reduce((s, v) => s + v, 0)).toBe(study.events);
    expect(m.events.every((v, i) => v >= 0 && v <= m.bins[i])).toBe(true);
    const r = policy(m.bins, m.events, 50);
    expect(r.tp + r.fn + r.tn + r.fp).toBe(7043);
    expect(m.ci[0]).toBeLessThan(m.auc);
    expect(m.ci[1]).toBeGreaterThan(m.auc);
  }
});
test("no treatment benefit means contact costs are lost", () => {
  expect(simulate(4, 0, 100, 20, 5000, 6, 0).last.mid).toBe(-5000);
  expect(simulate(4, 2, 100, 20, 0, 6, 1).last.high).toBe(0);
  expect(
    outlook(Array(12).fill(77), 4).every(
      (m) => m.mae === 0 && m.prediction === 77,
    ),
  ).toBe(true);
});
test("explore 3D markets, keyboard navigation and models", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./#atlas");
  await page.locator(".marketPick").filter({ hasText: "Saudi Arabia" }).click();
  await expect(page.locator("article h2").first()).toContainText("Saudi");
  await page.getByLabel("Timeline").fill("2010");
  await page.keyboard.press("Control+k");
  await page.getByRole("searchbox").fill("arena");
  await page.keyboard.press("Enter");
  await expect(page.getByText("CatBoost", { exact: true })).toBeVisible();
  await page.locator(".studio3 input").first().fill("67");
  await expect(page.getByText(/67%/).first()).toBeVisible();
  await page.getByLabel("Toggle theme").click();
  await expect(page.locator("html")).toHaveClass(/night/);
  expect(errors).toEqual([]);
});
test("briefing and private tabular exports", async ({ page }) => {
  await page.goto("./#desk");
  await page.getByLabel("Ask", { exact: true }).fill("mobile UAE 2025");
  await page.getByRole("button", { name: "Calculate" }).click();
  await expect(page.getByRole("status")).toContainText("United Arab Emirates");
  for (const name of ["CSV", "SVG", "PNG", "Excel", "PowerPoint"]) {
    const result = page.waitForEvent("download", { timeout: 12000 });
    await page.getByRole("button", { name, exact: true }).click();
    const dl = await result;
    expect(await dl.failure()).toBeNull();
    if (name === "PowerPoint") await dl.saveAs(".tmp/brief-test.pptx");
  }
  await page.goto("./#profile");
  await page
    .locator("input[type=file]")
    .setInputFiles({
      name: "sample.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(
        Object.keys(example).join(",") +
          "\n" +
          Object.values(example).join(","),
      ),
    });
  await page.getByRole("button", { name: "Score compatible rows" }).click();
  await expect(page.getByText(/1 scored/)).toBeVisible();
});
test("mobile RTL new workspaces fit", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("./#atlas");
  await page.getByRole("button", { name: "العربية" }).click();
  for (const id of [
    "atlas",
    "frontier",
    "segments",
    "profile",
    "desk",
    "twin",
    "trust",
  ]) {
    await page.goto("./#" + id);
    await expect(page.locator("nav a[aria-current]")).toHaveAttribute(
      "href",
      "#" + id,
    );
    await page.locator("article section").first().waitFor();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
      id,
    ).toBeLessThanOrEqual(391);
  }
});
