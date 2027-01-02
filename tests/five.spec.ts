import { test, expect } from "@playwright/test";
import { scenario } from "../lib/cohorts";
import { codes } from "../lib/catalog";
test("all markets produce bounded reproducible scenarios", () => {
  for (const c of codes) {
    const a = scenario(c, 55, 0, 5, 64);
    expect(a.rows).toEqual(scenario(c, 55, 0, 5, 64).rows);
    expect(a.risk).toBeGreaterThan(0);
    expect(a.risk).toBeLessThan(1);
    expect(a.bins.reduce((s, x) => s + x, 0)).toBe(64);
  }
});
test("network filtering and resolution", async ({ page }) => {
  await page.goto("/#cells");
  await expect(page.getByText("169,900", { exact: true })).toBeVisible();
  await page.getByLabel("Network", { exact: true }).selectOption("2");
  await expect(page.getByText("101,190", { exact: true })).toBeVisible();
  await page.getByLabel("Radio", { exact: true }).selectOption("LTE");
  await page.getByLabel("Resolution", { exact: true }).selectOption("6");
  await expect(page.locator(".map5 polygon").first()).toBeAttached();
});
test("retention economics allow no calls", async ({ page }) => {
  await page.goto("/#causal");
  await page.getByRole("button", { name: "Forest", exact: true }).click();
  await page.getByLabel("Value retained", { exact: true }).press("Home");
  await expect(page.locator(".stat5 b").last()).toHaveText("0%");
});
test("offline calculations preserve comparison in follow-up", async ({
  page,
}) => {
  await page.goto("/#copilot");
  await page.getByText("Compare UAE and Saudi Arabia", { exact: true }).click();
  await page.getByLabel("Question", { exact: true }).fill("fixed broadband");
  await page.getByRole("button", { name: "Calculate", exact: true }).click();
  await expect(page.locator(".panel5").first()).toContainText("4,886,852");
  await expect(page.locator(".panel5").first()).toContainText("15,300,025");
});
test("simulator links to release evidence", async ({ page }) => {
  await page.goto("/#cohorts");
  await page.getByText("Inspect model", { exact: true }).click();
  await expect(page.locator(".five code")).toHaveText(/^[0-9a-f]{64}$/);
});
test("five mobile workspaces fit RTL", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 820 });
  await page.goto("/#pipeline");
  await page.getByRole("button", { name: "العربية" }).click();
  for (const id of ["cells", "cohorts", "copilot", "causal", "pipeline"]) {
    await page.goto("/#" + id);
    await page
      .locator('nav [aria-current][href="#' + id + '"]')
      .waitFor({ state: "attached" });
    await page.locator(".five h2").first().waitFor();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
      id,
    ).toBeLessThanOrEqual(375);
  }
});
