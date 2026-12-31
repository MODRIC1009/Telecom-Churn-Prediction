import { test, expect } from "@playwright/test";
import Papa from "papaparse";
import { evidence, evidenceCsv } from "../lib/evidence";
import { plans } from "../lib/plans";
import { applyReport } from "../lib/feed";
import { evaluateReports } from "../lib/reports";
import frozen from "../data/tariff-review.json";

test("review covers every archived price without passing stale data off as daily", () => {
  expect(evidence).toHaveLength(plans.length);
  expect(evidence.filter((e) => e.method === "Manual")).toHaveLength(36);
  expect(evidence.filter((e) => e.method === "Missing")).toHaveLength(0);
  for (const e of evidence) expect(new URL(e.source).protocol).toBe("https:");
  const checked = Date.parse(frozen.checked);
  expect(() => applyReport(frozen, checked + 73 * 3600000)).toThrow();
  const feed = applyReport(frozen, checked);
  const rows = Papa.parse<Record<string, string>>(evidenceCsv(feed), {
    header: true,
  }).data;
  expect(rows.filter((r) => r.extracted_price !== "")).toHaveLength(154);
  expect(rows.every((r) => r.difference === "" || r.difference === "0")).toBe(
    true,
  );
  expect(rows.every((r) => r.review_date !== "")).toBe(true);
});
test("Q1 2026 is scored separately using the prior model", () => {
  const result = evaluateReports()[4];
  expect(result.estimate[0]).toBeCloseTo(5.887876, 5);
  expect(result.ridge).toBeCloseTo(0.724704, 5);
  expect(result.last).toBeCloseTo(2 / 3);
  expect(result.season).toBeCloseTo(1 / 3);
});
test("visitors can audit the snapshot offline and inspect held-out results", async ({
  page,
}) => {
  await page.goto("./#plans");
  await expect(page.getByText(/Source review.*190\/190/)).toBeVisible();
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download price evidence" }).click();
  const stream = await (await pending).createReadStream();
  let text = "";
  for await (const chunk of stream) text += chunk;
  const rows = Papa.parse<Record<string, string>>(text, { header: true }).data;
  expect(rows).toHaveLength(190);
  expect(rows.every((r) => !r.extracted_price)).toBe(true);
  await page.locator('nav a[href="#compare"]').click();
  await expect(page.getByText(/Ridge 0.725/)).toBeVisible();
  await expect(page.getByRole("link", { name: /Q1 2026/ })).toBeVisible();
});
