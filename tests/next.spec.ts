import { test, expect } from "@playwright/test";
import { example, score } from "../lib/score";
import study from "../lib/reliability.json";
test("coverage and flat geographic modes", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./#atlas");
  await page.getByLabel("Atlas indicator").selectOption("8");
  await expect(page.getByLabel("Timeline")).toHaveValue("2024");
  await page.getByRole("button", { name: "2D map" }).click();
  await expect(page.getByRole("button", { name: "2D map" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.locator(".marketPick").first().click();
  await expect(page.locator(".marketPick").first()).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  expect(errors).toEqual([]);
});
test("forecast target and report download", async ({ page }) => {
  await page.goto("./#forecast");
  await page.getByLabel("Forecast target").selectOption("4");
  await page.getByLabel("Forecast geography").selectOption("GCC");
  await page.getByLabel("Forecast model").selectOption("Bayesian trend");
  const event = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export projections" }).click();
  expect((await event).suggestedFilename()).toBe("outlook.csv");
});
test("follow up queries, dashboard layout and narrative", async ({ page }) => {
  await page.goto("./#desk");
  const input = page.getByLabel("Ask", { exact: true });
  for (const [q, r] of [
    ["Mobile UAE 2022", "2022"],
    ["what about 2023", "2023"],
    ["campaign 10000", "500"],
    ["predict churn", "risk"],
    ["Oman forecast 2029", "2029"],
  ]) {
    await input.fill(q);
    await input.press("Enter");
    await expect(page.getByRole("status")).toContainText(r);
  }
  await page.getByRole("button", { name: "Read report" }).click();
  await expect(
    page.getByText("Executive summary", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: /^\+ OMN/ }).click();
  await page.getByLabel("Layout name").fill("Watch");
  await page.getByRole("button", { name: "Save layout" }).click();
  await page.reload();
  await page.getByRole("button", { name: "Watch", exact: true }).click();
  await expect(page.getByRole("button", { name: "Resize" })).toBeVisible();
});
test("outcome monitoring on a local example", async ({ page }) => {
  await page.goto("./#profile");
  await page
    .locator("input[type=file][accept*='.csv']")
    .setInputFiles({
      name: "outcomes.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(
        Object.keys(example).join(",") +
          ",label,period\n" +
          Object.values(example).join(",") +
          ",1,2025-01\n" +
          Object.values(example).join(",") +
          ",0,2025-02",
      ),
    });
  await page.getByRole("button", { name: "Score compatible rows" }).click();
  await page.getByLabel(/Observed outcome/).selectOption("label");
  await page.getByLabel(/Observation month/).selectOption("period");
  await expect(page.getByText("2025-02", { exact: true })).toBeVisible();
});
test("simulation links restore only bounded assumptions", async ({ page }) => {
  await page.goto("./#twin?s=5,1,90,20,50000,20,1");
  await expect(page.locator(".studio3 input[type=range]").first()).toHaveValue(
    "5",
  );
  await page.getByRole("button", { name: "Share scenario" }).click();
  await expect(page.getByLabel("Scenario URL")).toHaveValue(
    /#twin\?s=5,1,90,20,50000,20,1/,
  );
  await page.getByRole("button", { name: "Conversion", exact: true }).click();
  await expect(page.getByText(/AUUC/).first()).toBeVisible();
});
test("outliers trigger review", () => {
  expect(
    score({
      ...example,
      tenure: "0",
      MonthlyCharges: "0",
      TotalCharges: "9000",
    }).distance,
  ).toBeGreaterThan(study.limit);
});
