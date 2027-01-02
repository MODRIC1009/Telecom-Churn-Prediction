import { test, expect } from "@playwright/test";
import { AxeBuilder } from "@axe-core/playwright";
import { readFile } from "node:fs/promises";
import {
  newCase10,
  readCase10,
  encode10,
  route10,
  paths10,
} from "../lib/case10";
test("Final scenario schema rejects invalid evidence, layout and spending", () => {
  for (const i of paths10.keys()) {
    const c = newCase10("OMN", i);
    expect(readCase10(encode10(c))).toEqual(c);
    expect(new Set(paths10[i]).size).toBe(5);
    expect(route10(c)).toBe(["oracle", "scientist", "universe"][i]);
  }
  const sample = newCase10("ARE", 0);
  for (const raw of [
    encode10(sample).replace("gulfsignal/10.0", "unknown"),
    encode10(sample).replace("National aggregates", "Unverified"),
    encode10(sample).replace('"left": "oracle"', '"left": "workspace"'),
    "x".repeat(65537),
  ])
    expect(() => readCase10(raw)).toThrow();
  sample.arena.turns.push({
    move: { ...sample.arena.move, budget: 1 },
    note: "",
  });
  expect(() => readCase10(encode10(sample))).toThrow();
});
test("Final round trip across five connected workspaces", async ({ page }) => {
  test.setTimeout(90000);
  await page.goto("/");
  await page.locator(".trips10 button").first().click();
  const rail = page.locator(".rail10");
  const q = page.getByLabel("Market question");
  await q.fill("Qatar mobile 2024");
  await q.press("Enter");
  await expect(rail).toContainText("Qatar");
  const next = () => rail.locator(".primary").click();
  await next();
  await expect(page.locator(".top85")).toContainText("Doha");
  await page.getByLabel("Timeline", { exact: true }).press("Home");
  await expect(page.locator(".top85")).toContainText("2010");
  await next();
  await page.getByLabel("Risk cutoff %").press("Home");
  await next();
  await page.getByLabel("Quarter note").fill("Plan A");
  await page.getByText("Commit quarter", { exact: true }).click();
  await expect(page.locator(".hero95")).toContainText("Q2");
  await next();
  await page.getByLabel("Pane ratio").press("ArrowRight");
  await expect(
    page.frameLocator('iframe[title="left panel"]').locator(".bar8"),
  ).toHaveCount(1, { timeout: 20000 });
  const dl = page.waitForEvent("download");
  await rail.getByText("Export scenario").click();
  const buffer = await readFile(await (await dl).path());
  const c = readCase10(buffer.toString("utf8"));
  expect(c.workspace.ratio).toBe(51);
  expect(c.market).toBe("QAT");
  expect(c.universe.month).toBe(-2);
  expect(c.scientist.cut).toBe(5);
  expect(c.arena.turns[0].note).toBe("Plan A");
  await page.goto("/");
  await page.reload();
  const input = page.getByLabel("Import scenario");
  await input.setInputFiles({
    name: "broken.json",
    mimeType: "application/json",
    buffer: Buffer.from("{}"),
  });
  await expect(page.locator(".journeys10 [role=alert]")).toBeVisible();
  await input.setInputFiles({
    name: "test.json",
    mimeType: "application/json",
    buffer,
  });
  await expect(page.getByLabel("Pane ratio")).toHaveValue("51");
  await rail.getByText("Back one step").click();
  await expect(page.locator(".hero95")).toContainText("Q2");
  await expect(page.locator(".arena95")).toContainText("Plan A");
  await rail.getByText("Back one step").click();
  await expect(page.getByLabel("Risk cutoff %")).toHaveValue("5");
});
test("Final low-memory Arabic and keyboard journeys", async ({ page }) => {
  await page.addInitScript(() =>
    Object.defineProperty(navigator, "deviceMemory", {
      value: 1,
      configurable: true,
    }),
  );
  await page.goto("/");
  const travel = page.locator(".trips10 button");
  await travel.last().focus();
  await page.keyboard.press("Enter");
  await expect(page.locator(".map85")).toBeVisible({ timeout: 15000 });
  await page.getByRole("button", { name: "العربية" }).click();
  await page.setViewportSize({ width: 375, height: 850 });
  await expect(page.locator(".rail10")).toContainText("الشبكة");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(376);
  await page.goto("/#overview");
  await travel.nth(1).click();
  await expect(page.locator(".science9")).toBeVisible();
  await expect(page.locator(".rail10 button[aria-current=step]")).toHaveCount(
    1,
  );
});
test("Final offline journey and accessible navigation", async ({
  page,
  context,
}) => {
  test.setTimeout(60000);
  await page.goto("/");
  await page.locator(".trips10 button").first().waitFor();
  const flags = await new AxeBuilder({ page })
    .include(".journeys10")
    .withRules([
      "button-name",
      "label",
      "aria-valid-attr-value",
      "link-name",
      "color-contrast",
    ])
    .analyze();
  expect(
    flags.violations.map((v) => [v.id, v.nodes.map((n) => n.target)]),
  ).toEqual([]);
  await page.getByText("Reduce motion", { exact: true }).click();
  await expect(page.locator("html")).toHaveClass(/calm10/);
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
    if (!navigator.serviceWorker.controller)
      await new Promise((resolve) =>
        navigator.serviceWorker.addEventListener("controllerchange", resolve, {
          once: true,
        }),
      );
  });
  try {
    await context.setOffline(true);
    await page.reload();
    await page.locator(".trips10 button").nth(1).click();
    await expect(page.locator(".science9")).toContainText("Tuned logistic");
    await page.emulateMedia({ media: "print" });
    await expect(page.locator(".actions10").first()).toBeHidden();
  } finally {
    await context.setOffline(false);
  }
});

import inventory from "../docs/inventory10.json";
test("Final inventory opens all 46 legacy routes", async ({ page }) => {
  test.setTimeout(180000);
  await page.emulateMedia({ reducedMotion: "reduce" });
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  expect(inventory).toHaveLength(46);
  for (const { route } of inventory) {
    const link = page.locator("nav a[href='#" + route + "']");
    await link.click();
    await expect(link).toHaveAttribute("aria-current", "page");
    await expect(page.locator("article h1")).toHaveText(
      (await link.getAttribute("aria-label"))!,
    );
    await expect
      .poll(
        () =>
          page.locator("article").evaluate(
            (el) =>
              Array.from(el.children)
                .filter((x) => !x.matches(".title,footer,script,link"))
                .map((x) => x.textContent || "")
                .join("")
                .trim().length,
          ),
        { message: route, timeout: 15000 },
      )
      .toBeGreaterThan(10);
    expect(errors, route).toEqual([]);
  }
});
