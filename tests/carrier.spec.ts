import { test, expect } from "@playwright/test";
import { carrierStudy, syntheticCarrier } from "../lib/carrier";
import { codes, networks } from "../lib/catalog";
const csv = syntheticCarrier("ARE", "du");

test("directory compatibility, ties and temporal isolation", () => {
  for (const code of codes)
    for (const [name] of networks[code]) {
      const { report, scores } = carrierStudy(syntheticCarrier(code, name));
      expect(report).toMatchObject({
        market: code,
        provider: name,
        training: 150,
        tested: 150,
      });
      expect(scores).toHaveLength(20);
      expect(report.auc).toBeGreaterThan(0.6);
    }
  const constant = csv
    .split("\r\n")
    .map((line, i) =>
      i
        ? line
            .split(",")
            .slice(0, 4)
            .concat(["1", "2", "3", "4", line.split(",")[8]])
            .join(",")
        : line,
    )
    .join("\r\n");
  expect(carrierStudy(constant).report.auc).toBe(0.5);
  const flip = csv
    .split("\r\n")
    .map((line) =>
      line.includes("2023-04-01")
        ? line.slice(0, -1) + (line.endsWith("1") ? "0" : "1")
        : line,
    )
    .join("\r\n");
  expect(carrierStudy(flip).scores).toEqual(carrierStudy(csv).scores);
});

test("reject leakage, invalid cohorts and unexpected fields", () => {
  for (const bad of [
    csv.replace("anon_00000001", "anon_00000000"),
    csv.replace(",du,", ",swyp,"),
    csv.replaceAll("2023-04-01", "2023-01-15"),
    csv.replace("2023-07-01", "2023-04-15"),
    csv.replace("token", "email"),
    csv.replace("2023-01-01", "2023-02-30"),
    csv.replaceAll(/,1\r\n/g, ",0\r\n"),
  ])
    expect(() => carrierStudy(bad)).toThrow();
  expect(() => carrierStudy(csv, Date.parse("2023-04-05"))).toThrow();
});

test("private study runs without requests and exports row numbers only", async ({
  page,
}) => {
  await page.goto("./#batch");
  await page.getByRole("button", { name: "Carrier validation" }).click();
  await page.waitForLoadState("networkidle");
  const requests: string[] = [];
  page.on("request", (r) => requests.push(r.url()));
  const input = page.locator("input[type=file][accept*='.csv']");
  await input.setInputFiles({
    name: "demo.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(csv),
  });
  await expect(page.getByText(/Unverified input/)).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByText("Experimental scores (20)").click();
  const stream = await (await download).createReadStream();
  let body = "";
  for await (const chunk of stream) body += chunk;
  expect(body).toContain("record,risk_30d");
  expect(body).not.toContain("anon_");
  expect(requests).toEqual([]);
  await input.setInputFiles({
    name: "invalid.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("invalid"),
  });
  await expect(page.locator("article [role=alert]")).toBeVisible();
  await expect(page.getByText(/Unverified input/)).toHaveCount(0);
});

test("session quotes support filtering and clearing", async ({ page }) => {
  await page.goto("./#plans");
  await page.getByText("Compare a current provider quote").click();
  for (const [field, v] of Object.entries({
    title: "Local example",
    price: "12.5",
    days: "30",
    gb: "10",
    minutes: "-1",
  }))
    await page.locator('form input[name="' + field + '"]').fill(v);
  await page.getByRole("button", { name: "Add quote" }).click();
  await expect(page.getByText(/Local example/)).toBeVisible();
  await page.getByLabel("Minimum GB").fill("20");
  await expect(page.getByText(/Local example/)).toHaveCount(0);
  await page.getByRole("button", { name: /Clear all local quotes/ }).click();
  await page.getByLabel("Minimum GB").fill("0");
  await expect(page.getByText(/Local example/)).toHaveCount(0);
});
