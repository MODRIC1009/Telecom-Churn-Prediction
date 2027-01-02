import { test, expect } from "@playwright/test";
import { score, example, campaign } from "../lib/score";
import parity from "./parity.json";
test("browser probabilities agree with the fitted Python model", () => {
  for (const fixture of parity) {
    const v = score(fixture.row);
    expect(v.risk).toBeCloseTo(fixture.expected, 10);
    expect(v.segment).toEqual(fixture.cluster);
  }
});
test("local model & campaign arithmetic", () => {
  const a = score(example);
  expect(a.risk).toBeGreaterThan(0);
  expect(() => score({ ...example, InternetService: "No" })).toThrow();
  expect(() => score({ ...example, tenure: "" })).toThrow();
  expect(campaign(8000, 100000, 20, 8, 350)).toMatchObject({
    contacts: 5000,
    spend: 100000,
    saved: 400,
    profit: 40000,
    roi: 0.4,
  });
  expect(campaign(20, 0, 20, 8, 100).roi).toBeNull();
});
test("market navigation, settings and Arabic mobile", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("./");
  await page.waitForLoadState("networkidle");
  await expect(page.locator(".stats").getByText("102.07M")).toBeVisible();
  await page.screenshot({ path: "test-results/overview.png" });
  await page.getByLabel("Region", { exact: true }).selectOption("ARE");
  await expect(page.locator(".stats").getByText("24.28M")).toBeVisible();
  await page.getByLabel("Year", { exact: true }).selectOption("2024");
  await expect(page.locator(".stats").getByText("22.41M")).toBeVisible();
  await page.locator('nav a[href="#forecast"]').click();
  await expect(page.getByText("Cross-market Ridge").first()).toBeVisible();
  await page.locator('nav a[href="#plans"]').click();
  await page.getByLabel("Market", { exact: true }).selectOption("QAT");
  await page.getByLabel("Minimum GB").fill("9999");
  await expect(page.getByText(/No match/)).toBeVisible();
  await page.getByRole("button", { name: "العربية" }).click();
  await expect(page.locator("html")).toHaveAttribute("dir", "rtl");
  await page.setViewportSize({ width: 390, height: 844 });
  for (const link of [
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
  ]) {
    await page.getByLabel("Menu", { exact: true }).click();
    await page.locator('nav a[href="#' + link + '"]').click();
    await expect(page.locator("nav a[aria-current]")).toHaveAttribute(
      "href",
      "#" + link,
    );
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(391);
    if (link === "overview")
      await page.screenshot({
        path: "test-results/mobile.png",
        fullPage: true,
      });
  }
  expect(errors).toEqual([]);
});
test("scoring, CSV validation, exports and threshold changes", async ({
  page,
}) => {
  await page.goto("./#predict");
  await expect(page.locator("progress")).toBeVisible();
  await page
    .getByRole("combobox", { name: "Internet service", exact: true })
    .selectOption("No");
  await expect(
    page.getByRole("combobox", { name: "Tech support" }),
  ).toHaveValue("No internet service");
  await page.locator('nav a[href="#batch"]').click();
  const csv = page.locator("input[type=file][accept*='.csv']");
  await csv.setInputFiles({
    name: "test.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("bad\n5"),
  });
  await expect(page.locator("article [role=alert]")).toBeVisible();
  await csv.setInputFiles({
    name: "test.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(
      Object.keys(example).join(",") + "\n" + Object.values(example).join(","),
    ),
  });
  await expect(page.getByText(/1 records/)).toBeVisible();
  const event = page.waitForEvent("download");
  await page.getByText("Excel ↓").click();
  expect((await event).suggestedFilename()).toBe("scores.xlsx");
  await page.locator('nav a[href="#research"]').click();
  await page.getByLabel("Threshold", { exact: true }).fill("30");
  await expect(page.getByText("Decision threshold · 30%")).toBeVisible();
});
