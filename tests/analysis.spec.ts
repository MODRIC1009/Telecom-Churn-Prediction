import { test, expect } from "@playwright/test";
import { survival, allocate, value, feedback, drift } from "../lib/analytics";
import { plans, shortlist } from "../lib/plans";
import { codes, networks } from "../lib/catalog";
import data from "../lib/coverage.json";
test("survival, censoring, discount and monthly timing", () => {
  const s = survival([
    { month: 1, events: 2, censored: 3 },
    { month: 2, events: 2, censored: 3 },
  ]);
  expect(s[1].n).toBe(5);
  expect(s[1].s).toBeCloseTo(0.48);
  expect(() => survival([{ month: 1, events: 0, censored: 0 }])).toThrow();
  expect(value(0, 12, 100, 0, 200)[11].net).toBe(1000);
  expect(value(100, 12, 100, 0, 200)[11].net).toBe(-200);
});
test("bounded campaign choices agree with exhaustive enumeration", () => {
  const offers = [
    { cap: 5, cost: 6, lift: 10, margin: 175 },
    { cap: 4, cost: 4, lift: 10, margin: 110 },
    { cap: 8, cost: 3, lift: 0, margin: 200 },
  ];
  for (let b = 0; b < 65; b++) {
    let best = 0;
    for (let a = 0; a <= 5; a++)
      for (let c = 0; c <= 4; c++)
        if (a * 6 + c * 4 <= b) best = Math.max(best, 11.5 * a + 7 * c);
    const r = allocate(offers, b);
    expect(r.spend).toBeLessThanOrEqual(b);
    expect(r.gain).toBeCloseTo(best);
    expect(r.counts[2]).toEqual(0);
    expect(r.counts[0] * 11.5 + r.counts[1] * 7).toBe(best);
  }
});
test("bilingual feedback and stable drift bins", () => {
  expect(feedback("not helpful").label).toBe(-1);
  expect(feedback("الخدمة غير جيدة").label).toBe(-1);
  expect(feedback("الدعم ممتاز").label).toBe(1);
  expect(feedback("good service bad internet").label).toBe(0);
  expect(drift([0, 1, 0.1, 0.5]).psi).toBeGreaterThan(0);
  expect(() => drift([Number.NaN])).toThrow();
});
test("source coverage and offers", () => {
  expect(data.rows.length).toBe(332);
  expect(plans.length).toBeGreaterThan(100);
  console.log(
    "offers",
    plans.length,
    "market/brand pairs",
    new Set(plans.map((p) => p.c + p.brand)).size,
  );
  for (const c of codes) {
    const matches = plans.filter((p) => p.c === c);
    expect(new Set(matches.map((p) => p.brand)).size).toBeGreaterThanOrEqual(2);
    for (const p of matches) {
      expect(networks[c].some(([n]) => n === p.brand)).toBeTruthy();
      expect(new URL(p.url).protocol).toBe("https:");
      expect(p.gb).toBeGreaterThan(0);
    }
  }
  expect(
    shortlist("ARE", 0, 0, 0, 28, false).some((p) => p.visitor),
  ).toBeFalsy();
  expect(plans.find((p) => p.name === "Sawa Like Plus")!.annual).toBeCloseTo(
    14 * 86.25,
  );
});
test("local workspaces, market coverage and scenario results", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./#coverage");
  await expect(page.locator(".barrow")).toHaveCount(6);
  await page.locator('[aria-label="Coverage year"]').selectOption("2023");
  await expect(
    page.locator(".barrow").filter({ hasText: "Kuwait" }),
  ).toContainText("99.9%");
  for (const section of [
    "compare",
    "plans",
    "roaming",
    "retention",
    "value",
    "feedback",
    "research",
  ]) {
    await page.locator('nav a[href="#' + section + '"]').click();
    await expect(page.locator("nav a[aria-current]")).toHaveAttribute(
      "href",
      "#" + section,
    );
    if (section === "compare") {
      await page.getByRole("button", { name: /Remove/ }).click();
      await expect(
        page.locator("table").first().locator("thead th"),
      ).toHaveCount(4);
    }
    if (section === "plans") {
      await page.locator("tbody button").first().click();
      await expect(page.getByText(/Shortlist/)).toBeVisible();
    }
    if (section === "roaming")
      await expect(page.getByText("Mobily · GCC ↗").first()).toBeVisible();
    if (section === "value") {
      await page.locator("textarea").fill("1,-1,10");
      await expect(page.locator("article [role=alert]")).toBeVisible();
    }
    if (section === "feedback") {
      await page.locator("textarea").fill("service is not good");
      await expect(page.locator(".negative")).toContainText("Negative");
    }
    if (section === "retention") {
      await page.getByLabel(/Shared budget/).fill("0");
      await expect(
        page.locator(".allocation strong.positive").first(),
      ).toContainText("0 /");
    }
    if (section === "research") {
      await expect(page.getByText("0.845", { exact: true })).toBeVisible();
    }
  }
  expect(errors).toEqual([]);
});
