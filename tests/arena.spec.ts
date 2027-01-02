import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { codes } from "../lib/catalog";
import { initial95, readLayout95 } from "../lib/studio95";
import {
  start95,
  advance95,
  setup95,
  issues95,
  spend95,
  baseline95,
  evaluate95,
  field95,
  optimize95,
  Turn,
} from "../lib/arena95";

test("Arena accounting, constraints and replay in every market", () => {
  for (const market of codes)
    for (const entry of [true, false]) {
      const g = { market, entry, seed: 42 };
      let s = start95(g);
      const turns: Turn[] = [];
      for (let i = 0; i < 8; i++) {
        const move = {
          ...setup95,
          build: 100,
          contacts: Math.min(120, s.users[0][0] + s.users[1][0]),
        };
        const r = advance95(g, s, move, 0);
        expect(r).toEqual(advance95(g, s, move, 0));
        expect(
          r.state.users.map((row) => row.reduce((a, b) => a + b, 0)),
        ).toEqual([1500, 1500]);
        expect(r.counts[0]).toBe(
          s.users[0][0] + s.users[1][0] - r.left + r.incoming,
        );
        expect(r.counts[0]).toBeLessThanOrEqual(r.state.capacity);
        expect(r.calls[0] + r.calls[1]).toBe(move.contacts);
        expect(r.cash).toBe(r.revenue - r.cost);
        expect(r.state.value).toBeCloseTo(s.value + r.cash / 1.02 ** (i + 1));
        expect(r.spend).toBe(spend95(s, move));
        turns.push({ move, note: "" });
        s = r.state;
      }
      const field = field95(g, turns.slice(0, 7));
      const match = evaluate95(g, field, turns[7].move);
      expect(match.values[0][0]).toBe(s.value);
      expect(match.regret).toBeGreaterThanOrEqual(0);
      expect(match.policies.every((x) => x.low <= x.high)).toBeTruthy();
    }
});
test("Arena rejects infeasible decisions and ranks feasible alternatives", () => {
  const g = { market: "ARE" as const, entry: false, seed: 5 },
    s = start95(g);
  for (const bad of [
    { limit: 0 },
    { budget: 0 },
    { ceiling: 1100 },
    { contacts: 1200 },
  ])
    expect(() => advance95(g, s, { ...setup95, ...bad }, 0)).toThrow();
  const field = field95(g, []);
  const top = optimize95(g, field, setup95);
  expect(top.length).toBeGreaterThan(2);
  expect(
    top.every(
      (x, i) =>
        !issues95(s, x.move).length && (i === 0 || x.score <= top[i - 1].score),
    ),
  ).toBeTruthy();
  const d = baseline95(s, setup95, false);
  expect(spend95(s, d)).toBe(0);
  expect(
    evaluate95(g, field, d).values.every((v) => v[0] === v[1]),
  ).toBeTruthy();
});
test("Studio accepts legacy settings and rejects malformed layouts", () => {
  const { left, right, ratio, code } = initial95;
  expect(readLayout95({ left, right, ratio, code }, true)).toEqual(initial95);
  for (const bad of [
    { left: "workspace" },
    { version: 2 },
    { code: "USA" },
    { ratio: 24 },
    { ratio: "60" },
    { height: 0 },
    { linked: 1 },
    { unexpected: "x" },
  ])
    expect(() => readLayout95({ ...initial95, ...bad })).toThrow();
});
test("Arena plan controls, quarter history and evidence export", async ({
  page,
}) => {
  test.setTimeout(60000);
  await page.goto("/#arena");
  const arena = page.locator(".arena95"),
    commit = arena.getByText("Commit quarter", { exact: true });
  await arena.getByText("Limits and risk").click();
  await arena.getByLabel("Quarterly budget").press("Home");
  await expect(commit).toBeDisabled();
  await expect(arena.getByRole("alert")).toBeVisible();
  await arena.getByText("Reset game").click();
  await arena.getByLabel("Starting position").selectOption("1");
  await arena.getByLabel("Quarter note").fill("Entry test");
  await commit.click();
  await expect(arena.locator(".hero95")).toContainText("Q2");
  await page.keyboard.press("Control+k");
  await page.getByLabel("Search", { exact: true }).fill("Undo quarter");
  await page.getByLabel("Search", { exact: true }).press("Enter");
  await expect(arena.getByLabel("Quarter note")).toHaveValue("Entry test");
  await arena.getByText("Apply best grid plan").click();
  for (let i = 0; i < 8; i++) await commit.click();
  await expect(commit).toBeDisabled();
  await expect(arena.locator(".hero95")).toContainText("Complete");
  const dl = page.waitForEvent("download");
  await arena.getByText("JSON", { exact: true }).click();
  const x = JSON.parse(await readFile(await (await dl).path(), "utf8"));
  expect(x.committed).toBe(8);
  expect(x.rows[7].state.value).toBe(x.result.values[0][0]);
  expect(x.turns[0].note).toBe("Entry test");
  await expect(arena.locator(".value95 strong")).toHaveText(
    x.rows[7].state.value.toLocaleString("en-US", { maximumFractionDigits: 2 }),
  );
  const md = page.waitForEvent("download");
  await arena.getByText("Bilingual report").click();
  const contents = await readFile(await (await md).path(), "utf8");
  expect(contents).toContain("مراجعة المشغل");
  expect(contents).toContain("Entry test");
  await arena.getByText("Briefing", { exact: true }).click();
  await page.keyboard.press("ArrowRight");
  await expect(arena.locator("dialog h2")).toContainText("2/3");
  await page.keyboard.press("Escape");
  await expect(arena.locator("dialog")).not.toBeVisible();
});
test("Studio keyboard resize, unlinked markets and layout round trip", async ({
  page,
}) => {
  test.setTimeout(60000);
  await page.goto("/#workspace");
  const studio = page.locator(".studio95");
  const ratio = studio.getByLabel("Pane ratio");
  await ratio.press("ArrowRight");
  await expect(ratio).toHaveValue("51");
  await studio.getByText("Undo layout", { exact: true }).click();
  await expect(ratio).toHaveValue("50");
  await studio.getByText("Redo layout", { exact: true }).click();
  await studio.getByText("Link markets", { exact: true }).click();
  await studio.getByLabel("Right market", { exact: true }).selectOption("BHR");
  await expect(studio.locator("iframe").nth(1)).toHaveAttribute(
    "src",
    /market=BHR/,
  );
  const file = page.waitForEvent("download");
  await studio.getByText("Export layout").click();
  const buffer = await readFile(await (await file).path());
  await studio.getByText("Reset layout").click();
  const upload = studio.getByLabel("Import layout", { exact: true });
  await upload.setInputFiles({
    name: "a.json",
    mimeType: "application/json",
    buffer,
  });
  await expect(studio.getByLabel("Right market", { exact: true })).toHaveValue(
    "BHR",
  );
  await upload.setInputFiles({
    name: "bad.json",
    mimeType: "application/json",
    buffer: Buffer.from("{}"),
  });
  await expect(studio.getByRole("status")).toContainText("Invalid layout");
  await expect(ratio).toHaveValue("51");
  await studio.getByText("Present layout").click();
  await page.keyboard.press("Escape");
  await expect(ratio).toBeVisible();
});
test("Arena Arabic mobile and keyboard briefing", async ({ page }) => {
  await page.goto("/#arena");
  await page.getByRole("button", { name: "العربية" }).click();
  await page.setViewportSize({ width: 375, height: 830 });
  const v = page.locator(".arena95");
  await expect(v).toContainText("اعتماد الربع");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(376);
  await v.getByText("العرض", { exact: true }).click();
  await expect(v.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(v.getByRole("dialog")).toBeHidden();
});
