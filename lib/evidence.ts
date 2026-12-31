import frozen from "../data/tariff-review.json";
import { plans } from "./plans";
import { markets } from "./catalog";
import { applyReport } from "./feed";
import Papa from "papaparse";

export const archiveURL =
  "https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/2d4a9c6211d555b717d2344ae6f9bff80439f4be/tariffs.json";
// An immutable comparison at the historical capture time, never a live price.
const archived = applyReport(frozen, Date.parse(frozen.checked));

// Independent readings of public provider listings, 1 January 2027 (Dubai).
// Each tuple contains the published fee, base GB, minutes, and days (0 = monthly).
type Manual = [string, string, string, number[][], string?];
const readings: Manual[] = [
  [
    "ARE",
    "e& UAE",
    "combo-packs",
    [
      [35, 0.5, 15, 0],
      [50, 0.75, 30, 0],
      [100, 1.5, 100, 0],
      [150, 3, 150, 0],
      [200, 5, 200, 0],
    ],
  ],
  [
    "ARE",
    "e& UAE",
    "wasel-flexi",
    [
      [31.5, 0.5, 0, 28],
      [52.5, 1, 0, 28],
      [105, 3, 0, 28],
      [157.5, 6, 0, 28],
      [210, 10, 0, 28],
      [315, 20, 0, 28],
      [630, 50, 0, 28],
    ],
  ],
  [
    "SAU",
    "Red Bull MOBILE",
    "redbullmobile.sa",
    [
      [120, 50, 1050, 30],
      [130, 55, 1200, 30],
    ],
  ],
  ["SAU", "Zain", "shabab-49", [[49, 2, 100, 28]]],
  ["BHR", "Zain", "Renew-More", [[8.5, 12, 500, 30]]],
  [
    "ARE",
    "du",
    "du.ae/postpaid",
    [
      [125, 4, 100, 0],
      [200, 13, 400, 0],
    ],
  ],
  ["SAU", "Jawwy", "jawwysim70", [[80.5, 10, 500, 30]]],
  ["KWT", "Zain", "eezee-plans", [[5, 30, 100, 30]]],
  [
    "OMN",
    "Omantel",
    "mobile-prepaid",
    [
      [3, 2.5, 35, 7],
      [15, 25, 300, 84],
    ],
    "https://protect.omantel.om/en/personal/mobile-prepaid",
  ],
  ["OMN", "Renna", "rennamobile.com", [[20, 50, 500, 28]]],
  [
    "BHR",
    "stc",
    "orderprepaidvoicesim",
    [
      [7.5, 10, 200, 0],
      [8.5, 15, 200, 0],
      [9.5, 20, 400, 0],
      [11, 30, 500, 0],
    ],
    "https://shop.stc.com.bh/index.php?path=133&route=product%2Fcategory",
  ],
  [
    "BHR",
    "stc",
    "orderprepaidvoicesim",
    [
      [11, 50, 0, 30],
      [9.5, 32, 0, 30],
      [8.5, 20, 0, 30],
    ],
    "https://shop.stc.com.bh/index.php?path=134&route=product%2Fcategory",
  ],
  ["KWT", "stc", "helpcenter", [[7, 30, 0, 30]]],
  ["SAU", "stc", "productId=SRVPRO1135625", [[86.25, 20, 600, 28]]],
  [
    "SAU",
    "stc",
    "auto-renewable-packages",
    [
      [34.5, 1, 0, 0],
      [109.25, 10, 0, 0],
      [138, 40, 0, 0],
      [184, 100, 0, 0],
    ],
  ],
];

export const evidence = plans.map((p, i) => {
  const manual = readings.filter(
    ([c, brand, part, rows]) =>
      p.c === c &&
      p.brand === brand &&
      p.url.includes(part) &&
      rows.some(
        ([price, gb, mins, days]) =>
          price === p.price &&
          gb === p.gb &&
          mins === p.minutes &&
          days === p.days,
      ),
  );
  const automatic =
    archived.extracted.has(i) && archived.offers[i].price === p.price;
  const method = automatic
    ? p.url.includes(".pdf#")
      ? "PDF"
      : "HTML"
    : manual.length === 1
      ? "Manual"
      : "Missing";
  return {
    method,
    source: manual[0]?.[4] ?? p.url,
    reviewed: automatic
      ? frozen.checked
      : manual.length === 1
        ? "2027-01-01 (Dubai)"
        : "",
  };
});
export function evidenceCsv(feed?: ReturnType<typeof applyReport>) {
  return Papa.unparse(
    plans.map((p, i) => {
      const daily = feed?.extracted.has(i) ? feed.offers[i] : undefined;
      const { source, method, reviewed } = evidence[i];
      return {
        market: p.c,
        provider: p.brand,
        offer: p.name,
        currency: markets[p.c][2],
        snapshot_price: p.price,
        gb: p.gb,
        minutes: p.minutes === -1 ? "Unlimited" : p.minutes,
        validity_days: p.days || "monthly",
        terms: p.detail,
        visitor: p.visitor,
        review_method: method,
        review_date: reviewed,
        review_url: source,
        archive: method === "HTML" || method === "PDF" ? archiveURL : "",
        monitor_url: p.url,
        monitor_checked_utc: feed?.checked ?? "",
        monitor_status:
          feed?.sources.find(([u]) => u === p.url.split("#")[0])?.[1] ?? "",
        extracted_price: daily ? daily.price : "",
        difference: daily ? +(daily.price - p.price).toFixed(4) : "",
      };
    }),
    { escapeFormulae: true },
  );
}
