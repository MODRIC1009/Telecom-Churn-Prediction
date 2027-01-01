import { test, expect } from "@playwright/test";
import { codes, networks } from "../lib/catalog";
import { applyReport } from "../lib/feed";
import { plans } from "../lib/plans";
import { passList } from "../lib/passes";
import { evaluateReports, disclosures } from "../lib/reports";
const urls = Array.from(
  new Set([...plans, ...passList].map((p) => p.url.split("#")[0])),
);
const report = {
  version: 1,
  checked: new Date().toISOString(),
  sources: urls.map((u) => [u, "matched"]),
  quotes: [["OMN", "Ooredoo", 3, 0, 28, 3.5]],
};
test("all directory brands have a sourced example and all home markets have passes", () => {
  for (const c of codes) {
    expect(passList.some((p) => p.c === c)).toBe(true);
    for (const [name] of networks[c])
      expect(
        plans.some((p) => p.c === c && p.brand === name) ||
          passList.some((p) => p.c === c && p.name.startsWith(name + " ·")),
      ).toBe(true);
  }
});
test("prices must match the exact offer, source and freshness constraints", () => {
  const feed = applyReport(report);
  expect(feed.count).toBe(1);
  expect(feed.offers.find((p) => p.detail.includes("Web "))?.annual).toBe(49);
  for (const bad of [
    { sources: [] },
    { checked: "2020-01-01" },
    { quotes: [...report.quotes, ...report.quotes] },
    { quotes: [["OMN", "Ooredoo", 3, 0, 28, 999]] },
    { sources: urls.map((u) => [u, "manual"]) },
  ])
    expect(() => applyReport({ ...report, ...bad })).toThrow();
});
test("rolling pooled fit excludes the predicted release", () => {
  const rows = disclosures.map((x) => x[2]);
  const expected = evaluateReports();
  expect(expected.length).toBe(5);
  for (let i = 4; i < 9; i++)
    expect(
      evaluateReports(rows.map((r, j) => (i === j ? [1, 9, 2] : r)))[i - 4]
        .estimate,
    ).toEqual(expected[i - 4].estimate);
  console.log(
    "MAE",
    ["ridge", "last", "season"].map(
      (k) =>
        expected
          .slice(0, 4)
          .reduce((s, r) => s + r[k as "ridge" | "last" | "season"], 0) / 4,
    ),
  );
});
test("daily report updates and restores the catalogue", async ({ page }) => {
  await page.route(
    "https://raw.githubusercontent.com/MODRIC1009/Telecom-Churn-Prediction/main/data/tariffs.json",
    (route) => route.fulfill({ json: report }),
  );
  await page.goto("./#plans");
  await page.getByLabel("Market", { exact: true }).selectOption("OMN");
  await page.getByRole("button", { name: "Load daily price check" }).click();
  await expect(page.getByText(/1 prices parsed/)).toBeVisible();
  await expect(
    page
      .locator("tr")
      .filter({ hasText: "Web " })
      .getByText("3.5", { exact: true }),
  ).toBeVisible();
  const only = page.getByRole("checkbox", { name: "Extracted offers only" });
  await only.check();
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await only.uncheck();
  await page.getByLabel("Market", { exact: true }).selectOption("QAT");
  await expect(
    page.getByText("Snapshot · PDF unchanged").first(),
  ).toBeVisible();
  await page.getByLabel("Market", { exact: true }).selectOption("OMN");
  await page.getByRole("button", { name: "Restore snapshot" }).click();
  await expect(page.locator("tr").filter({ hasText: "Web " })).toHaveCount(0);
});

test("reviewed PDF rows are bound to their source document and marked separately", () => {
  const quote = ["QAT", "Ooredoo", 30, 1000, 180, 250];
  const feed = applyReport({ ...report, quotes: [quote] });
  const match = feed.offers.find((p) => p.name === "Hala Super 250")!;
  expect(match.annual).toBe(750);
  expect(match.detail).toContain(" · PDF ");
  expect(plans.find((p) => p.name === "Hala Super 40")?.days).toBe(28);
  expect(plans.find((p) => p.name === "Hala Super 15")?.days).toBe(7);
  expect(() =>
    applyReport({
      ...report,
      quotes: [quote],
      sources: urls.map((u) => [u, "changed"]),
    }),
  ).toThrow();
});

test("same allowances require an explicit Kuwaiti plan name", () => {
  const q = ["KWT", "Ooredoo", 100, 100, 30, 5.25];
  expect(() => applyReport({ ...report, quotes: [q] })).toThrow();
  const updated = applyReport({
    ...report,
    quotes: [[...q, "ANA Basic"]],
  }).offers;
  expect(updated.find((p) => p.name === "ANA Basic")?.price).toBe(5.25);
  expect(updated.find((p) => p.name === "ANA All in One")?.price).toBe(6);
});
