import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import data from "../lib/scientist9.json";

test("Scientist decisions, control and replay export", async ({ page }) => {
  await page.goto("/#scientist");
  const view = page.locator(".science9");
  await expect(view.locator(".rank9")).toHaveCount(5);
  await view.getByText("Shuffled labels", { exact: true }).click();
  await expect(view).toContainText("Negative control");
  await view.getByLabel("Risk cutoff %").press("Home");
  await view.getByLabel("Missed churn weight").press("End");
  const c = data.models[4].thresholds[0];
  await expect(view.locator("[aria-live]")).toContainText(
    String(c.fp + 20 * c.fn),
  );
  const file = page.waitForEvent("download");
  await view.getByText("JSON", { exact: true }).click();
  const audit = JSON.parse(await readFile(await (await file).path(), "utf8"));
  expect(audit.study.recipe).toBe(data.recipe);
  expect(audit.view.cut).toBe(5);
  expect(audit.view.falseNegativeCost).toBe(20);
  await view.getByText("Feature search", { exact: true }).click();
  await view.getByLabel("Inspect trial").press("End");
  await expect(view.locator("tbody").first().locator("tr")).toHaveCount(16);
  await view.getByText("Resilience", { exact: true }).click();
  await view.getByText("75.0%", { exact: true }).click();
  await expect(view).toContainText(
    data.federated.fits[3].rounds[23].brier.toFixed(4),
  );
  await view.getByText("Forecasts", { exact: true }).click();
  await view.getByText("95.0%", { exact: true }).click();
  await expect(view.locator("tbody tr")).toHaveCount(6);
  await view.getByText("Randomized trial", { exact: true }).click();
  await expect(view).toContainText("includes zero");
  await view.getByLabel("Cost per contact").press("Home");
  await expect(view.locator("[aria-live]")).toContainText("352.36");
  await view.getByText("Reproduce", { exact: true }).click();
  await expect(view).toContainText(data.sources.Orange);
});
test("Scientist Arabic mobile views", async ({ page }) => {
  await page.goto("/#scientist");
  await page.getByRole("button", { name: "العربية" }).click();
  await page.setViewportSize({ width: 375, height: 840 });
  const tabs = page.locator(".science9 > .actions9 button");
  await expect(tabs).toHaveCount(6);
  for (let i = 0; i < 6; i++) {
    await tabs.nth(i).click();
    await expect(tabs.nth(i)).toHaveAttribute("aria-pressed", "true");
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(376);
  }
});
