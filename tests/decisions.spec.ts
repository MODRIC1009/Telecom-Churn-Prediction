import { test, expect } from "@playwright/test";
import { frontier, lifecycle } from "../lib/decisions";
test("Pareto allocations obey spend, cohort and contact limits", () => {
  for (const [budget, capacity, shock, count] of [
    [0, 0, 3, 1],
    [112000, 7500, 4, 2],
    [95000, 6300, 7, 1],
  ]) {
    const a = frontier(budget, capacity, shock, count);
    expect(a.length).toBeGreaterThan(0);
    for (const r of a) {
      expect(r.spend).toBeLessThanOrEqual(budget);
      expect(r.reach * count).toBeLessThanOrEqual(capacity);
      expect(r.a <= 5000 && r.b <= 3000).toBe(true);
      expect(r.floor).toBeLessThanOrEqual(r.profit + 0.0001);
      expect(
        a.some(
          (o) =>
            o.profit > r.profit && o.reach >= r.reach && o.floor >= r.floor,
        ),
      ).toBe(false);
    }
  }
});
test("identical renewal terms leave value unchanged", () => {
  const a = lifecycle([100, 12, 90, 3, 1, 0, 0, 0, 5]);
  expect(a.every((r) => r.delta === 0)).toBe(true);
});
test("search, contrast, and country-linked offer navigation", async ({
  page,
}) => {
  await page.goto("./#atlas");
  await page.locator(".marketPick").first().waitFor();
  await page.keyboard.press("Control+k");
  await page.getByText("Toggle high contrast").click();
  await expect(page.locator("html")).toHaveClass(/contrast/);
  const search = page.getByRole("searchbox");
  await search.fill("Omantel");
  await search.press("Enter");
  await expect(page.locator("article input").first()).toHaveValue("Omantel");
  await page.goto("./#predict");
  await page.getByLabel("Target risk").fill("40");
  await page.getByLabel("Sensitivity field").selectOption("tenure");
  await expect(page.getByText("Log-odds waterfall")).toBeVisible();
});
