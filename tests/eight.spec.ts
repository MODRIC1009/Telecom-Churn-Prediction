import { test, expect } from "@playwright/test";
import {
  interpret,
  investigate,
  monitor,
  Request8,
  value,
} from "../lib/oracle8";
import { codes } from "../lib/catalog";
import { readFile } from "node:fs/promises";
const start: Request8 = {
  scope: codes,
  metric: 0,
  sort: "level",
  year: 2025,
  base: 2024,
};
test("Oracle bilingual parsing and bounded scope", () => {
  const q = interpret("UAE vs Saudi broadband 2024", start)!;
  expect(q).toEqual(interpret("الإمارات السعودية ثابت ٢٠٢٤", start));
  expect(q.scope.sort()).toEqual(["ARE", "SAU"]);
  expect(interpret("and 2022", q)).toMatchObject({
    year: 2022,
    metric: 1,
    scope: q.scope,
  });
  expect(interpret("GCC mobile per 100 people 2025", start)).toEqual(start);
  for (const s of [
    "Oman churn",
    "UAE vs Spain mobile",
    "UAE price 2024",
    "population 2030",
    "2020 2021 2022",
    "forecast",
    "Qatar internet and population",
    "growth 2000",
    "GDP",
    "UAE weather",
  ])
    expect(interpret(s, start), s).toBeNull();
});
test("Oracle observations, differences and monitor boundaries", () => {
  const a = investigate(start);
  expect(a.observed).toHaveLength(5);
  expect(a.rows[0].c).toBe("ARE");
  expect(a.rows[5].score).toBeNull();
  expect(
    investigate(interpret("GCC mobile price 2025", start)!).rows.find(
      (x) => x.c === "ARE",
    )?.score,
  ).toBe(0.71);
  const g = investigate(
    interpret("GCC population growth 2020 to 2025", start)!,
  );
  expect(g.rows.find((x) => x.c === "ARE")?.score).toBe(
    11513149 - value("ARE", 2020, 4)!,
  );
  expect(monitor(2004).every((x) => x.z === null)).toBeTruthy();
  for (let year = 2000; year <= 2025; year++) {
    const rows = monitor(year);
    expect(rows.length).toBe(30);
    for (const x of rows)
      if (x.mad === 0 || x.n < 5 || x.change === null) expect(x.z).toBeNull();
  }
});
test("Oracle comparison, audit and mobile Arabic", async ({ page }) => {
  test.setTimeout(60000);
  await page.goto("/#oracle");
  const q = page.getByLabel("Market question");
  await expect(q).toBeVisible();
  const links = await page
    .locator("nav a")
    .evaluateAll((els) =>
      els.map((a) => a.getAttribute("href")?.slice(1)).sort(),
    );
  expect(links).toEqual(
    [
      ...[
        "overview",
        "operators",
        "compare",
        "coverage",
        "plans",
        "roaming",
        "forecast",
        "predict",
        "batch",
        "retention",
        "value",
        "feedback",
        "research",
        "sources",
        "atlas",
        "frontier",
        "twin",
        "trust",
        "segments",
        "desk",
        "profile",
        "cells",
        "causal",
        "cohorts",
        "copilot",
        "pipeline",
        "terrain",
        "neural",
        "policy",
        "privacy",
        "drift",
        "tests",
        "strategy",
        "command",
        "economy",
        "graph",
        "stream",
        "placement",
        "world",
        "query",
        "papers",
        "workspace",
      ],
      "oracle",
      "universe",
      "scientist",
      "arena",
    ].sort(),
  );
  await expect(page.locator(".ask8")).toHaveCSS("background-image", /gradient/);
  await page.locator(".finding8").first().click();
  await expect(page.locator(".context8")).toContainText("Median annual change");
  await page.getByText("GCC mobile 2025", { exact: true }).click();
  await expect(page.locator("nav a[href^='#']")).toHaveCount(46);
  await expect(page.locator(".bar8")).toHaveCount(6);
  await q.fill("UAE churn");
  await q.press("Enter");
  await expect(page.locator(".ask8 [role=alert]")).toBeVisible();
  await page.getByText("UAE vs Saudi broadband 2024", { exact: true }).click();
  await expect(page.locator(".bar8")).toHaveCount(2);
  await q.fill("2023");
  await q.press("Enter");
  const dl = page.waitForEvent("download");
  await page.getByText("Export evidence").click();
  const audit = JSON.parse(await readFile(await (await dl).path(), "utf8"));
  expect(audit.request.year).toBe(2023);
  expect(audit.rows).toHaveLength(2);
  expect(audit.source.indicator).toBe("IT.NET.BBND.P2");
  expect(audit.monitor.checks).toHaveLength(30);
  await page.getByRole("button", { name: "العربية" }).click();
  await page.setViewportSize({ width: 375, height: 810 });
  await page.getByText("الخليج سعر المحمول ٢٠٢٥", { exact: true }).click();
  await expect(page.locator(".bar8")).toHaveCount(6);
  await expect(page.locator(".oracle8")).toContainText("0.71");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(376);
});
