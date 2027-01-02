import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { codes } from "../lib/catalog";
import {
  initial85,
  plan85,
  simulate85,
  field85,
  link85,
  read85,
  site85,
  loss85,
  budgets,
} from "../lib/universe85";

test("Universe grid and radio assumptions", () => {
  expect(site85(0)).toEqual({ x: 2, y: 2, id: 0 });
  expect(site85(35)).toEqual({ x: 22, y: 22, id: 35 });
  expect(loss85(10, 3500, 0) - loss85(1, 3500, 0)).toBeCloseTo(28);
  expect(loss85(1, 3500, 60)).toBeGreaterThan(loss85(1, 3500, 0));
  expect(loss85(1, 26000, 0)).toBeGreaterThan(loss85(1, 700, 0));
  const f = field85("ARE", initial85),
    rain = field85("ARE", { ...initial85, weather: 2 });
  expect(
    rain.cells.every((p, i) => p.signals[0].db <= f.cells[i].signals[0].db),
  ).toBeTruthy();
  expect(field85("ARE", { ...initial85, weather: 1 }).capacity).toBeLessThan(
    f.capacity,
  );
  expect(
    read85(new URLSearchParams("month=100&fail=11&seed=1.2&band=-1")),
  ).toEqual(initial85);
});
test("Universe conserves accounts, enforces capacity and restores sites across all six markets", () => {
  for (const code of codes) {
    const track = plan85(code, 42, 20);
    expect(track.map((row) => row.reduce((n, x) => n + x.n, 0))).toEqual(
      Array(61).fill(3000),
    );
    expect(track[14]).toEqual(plan85(code, 42, 20)[14]);
    for (const budget of budgets.keys()) {
      const s = { ...initial85, budget, capacity: 100, backup: 1, weather: 3 };
      const f = field85(code, s),
        a = simulate85(f, s, track[14][0].n);
      expect(f.sites).toHaveLength(budgets[budget]);
      expect(a.towers[0].used).toBe(0);
      expect(a.down).toBe(0);
      expect(a.towers.every((x) => x.used <= f.capacity)).toBeTruthy();
      expect(
        a.cells.every((x) => x.served <= x.need && Number.isFinite(x.db)),
      ).toBeTruthy();
      expect(a.cells.reduce((n, p) => n + p.need, 0)).toBe(a.n);
      expect(a.cells.reduce((n, p) => n + p.served, 0)).toBe(a.served);
      expect(a.radio + a.satellite + a.lost).toBe(a.n);
      expect(a.satellite).toBeLessThanOrEqual(120);
      expect(a.served).toBeGreaterThanOrEqual(
        simulate85(f, { ...s, backup: 0 }, a.n).served,
      );
      const restored = simulate85(f, { ...s, month: 18 }, a.n);
      expect(restored.down).toBe(-1);
      expect(restored.served).toBe(
        simulate85(f, { ...s, month: 11 }, a.n).served,
      );
      expect(
        read85(new URLSearchParams(link85(code, s).split("?")[1])),
      ).toEqual(s);
    }
  }
});
test("Universe keyboard timeline, recovery, local pins, SVG and Arabic fallback", async ({
  page,
}) => {
  test.setTimeout(60000);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#universe?market=OMN");
  const panel = page.locator(".universe85"),
    time = page.getByLabel("Timeline", { exact: true });
  await expect(panel.locator(".map85")).toBeVisible();
  await expect(panel.locator(".top85 b")).toHaveText("Outage");
  await expect(panel.locator(".delta85")).toBeVisible();
  await time.press("Home");
  await expect(panel.locator(".top85")).toContainText("2010");
  await expect(panel.locator(".stat5")).toHaveCount(0);
  await panel.getByText("Run simulation", { exact: true }).click();
  await panel.getByText("Restore M18", { exact: true }).click();
  await expect(panel.locator(".top85 b")).toHaveText("Restored");
  await expect(panel.locator(".delta85")).toHaveCount(0);
  await panel.getByLabel("Weather", { exact: true }).selectOption("3");
  await expect(panel).toContainText("26.46");
  await panel.getByText("Satellite backup").click();
  await panel.getByText("Save scenario").click();
  await page.reload();
  await panel.locator(".pin85 a").first().click();
  await expect(time).toHaveValue("18");
  await expect(panel.getByText("Satellite backup")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  const file = page.waitForEvent("download");
  await panel.getByText("SVG", { exact: true }).click();
  const xml = await readFile(await (await file).path(), "utf8");
  expect(xml).toContain("fictional radio simulation");
  expect(xml).toContain("OMN");
  await panel.getByText("Play", { exact: true }).click();
  await expect(time).not.toHaveValue("18");
  await panel.getByText("Pause", { exact: true }).click();
  await page.getByRole("button", { name: "العربية" }).click();
  await expect(panel).toContainText("مسقط");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(391);
});
test("Universe desktop switches to 2D and preserves the market", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/#universe?market=KWT");
  const panel = page.locator(".universe85");
  await expect(panel.locator("canvas,.map85").first()).toBeVisible({
    timeout: 15000,
  });
  await panel.getByText("2D", { exact: true }).click();
  await expect(panel.locator(".map85")).toBeVisible();
  await panel.getByLabel("Market", { exact: true }).selectOption("BHR");
  await expect(panel.locator(".top85")).toContainText("Manama");
  await panel.getByText("Reset", { exact: true }).click();
  await expect(panel.locator(".top85")).toContainText("M14");
  expect(errors).toEqual([]);
});
