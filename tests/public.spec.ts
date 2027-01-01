import { test, expect, Page } from "@playwright/test";
import Papa from "papaparse";

async function csv(page: Page, label: RegExp) {
  const waiting = page.waitForEvent("download");
  await page.getByRole("button", { name: label }).click();
  const file = await waiting;
  let body = "";
  for await (const chunk of await file.createReadStream()) body += chunk;
  return Papa.parse<Record<string, string>>(body, { header: true }).data;
}
test("public customer study compares two models with complete error counts", async ({
  page,
}) => {
  await page.goto("./#research");
  await expect(page.getByText("Public churn benchmark · Iran")).toBeVisible();
  await expect(page.getByText(/384 correct/)).toBeVisible();
  await page.getByLabel("Benchmark model").selectOption("logistic");
  await expect(page.getByText(/213 correct/)).toBeVisible();
  await page.getByLabel("Benchmark threshold").fill("0");
  await expect(page.getByText(/474 correct/)).toBeVisible();
  const rows = await csv(page, /Results CSV/);
  expect(rows).toHaveLength(38);
  for (const r of rows)
    expect(
      +r.true_positive +
        +r.true_negative +
        +r.false_positive +
        +r.false_negative,
    ).toBe(3150);
});
test("carrier study works without uploaded files and labels synthetic exports", async ({
  page,
}) => {
  await page.goto("./#batch");
  await page.getByRole("button", { name: "Carrier validation" }).click();
  await page.getByRole("button", { name: "Run synthetic study" }).click();
  await expect(page.getByText(/Synthetic example/).first()).toBeVisible();
  const rows = await csv(page, /Study report/);
  expect(rows[0].source).toBe("synthetic");
  await page.getByLabel("Template provider").selectOption("OMN/Omantel");
  await expect(page.getByRole("button", { name: /Study report/ })).toHaveCount(
    0,
  );
});
test("directory export reconciles every offer and pass and respects search", async ({
  page,
}) => {
  await page.goto("./#operators");
  const rows = await csv(page, /Directory CSV/);
  expect(rows).toHaveLength(28);
  expect(rows.reduce((n, r) => n + Number(r.offers), 0)).toBe(190);
  expect(rows.reduce((n, r) => n + Number(r.roaming_passes), 0)).toBe(16);
  expect(rows.every((r) => r.regulator_site.startsWith("https://"))).toBe(true);
  await page.getByRole("searchbox").fill("swyp");
  expect(await csv(page, /Directory CSV/)).toHaveLength(1);
});
