import { presentation } from "./catalog";
const base = "https://www.ooredoo.com/wp-content/uploads/";
export const disclosures: [string, string, number[]][] = [
  [
    "Q1 2024",
    base + "2024/05/1.0-presentation-Q1-2024-FINAL_.pdf#page=34",
    [5, 3, 2],
  ],
  [
    "H1 2024",
    base + "2024/08/1.0-presentation-H1-2024-FINAL-0508.pdf#page=36",
    [6, 3, 3],
  ],
  [
    "9M 2024",
    base + "2024/11/1.0-presentation-Q3-2024-FINAL.pdf#page=35",
    [6, 3, 4],
  ],
  ["FY 2024", base + "2025/02/1.0-presentation-FINAL.pdf#page=34", [6, 3, 4]],
  [
    "Q1 2025",
    base + "2025/05/1.0-presentation-Q1-2025-FINAL.pdf#page=30",
    [6, 2, 2],
  ],
  [
    "H1 2025",
    base + "2025/07/1.0-presentation-H1-2025-FINAL.pdf#page=32",
    [6, 2, 3],
  ],
  [
    "9M 2025",
    base + "2025/10/1.0-presentation-Q3-2025-FINAL.pdf#page=34",
    [6, 2, 3],
  ],
  ["FY 2025", presentation, [6, 2, 3]],
  [
    "Q1 2026",
    base + "2026/05/ORDS_Presentation-Q1-2026.pdf#page=30",
    [5, 2, 2],
  ],
];
const avg = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
// Predict a subsequent disclosure, never an individual outcome.
export function nextReport(history: number[][]) {
  const x = history.slice(0, -1).flat(),
    y = history.slice(1).flat();
  const mx = avg(x),
    my = avg(y);
  const slope =
    x.reduce((s, v, i) => s + (v - mx) * (y[i] - my), 0) /
    (1 + x.reduce((s, v) => s + (v - mx) ** 2, 0));
  return history.at(-1)!.map((v) => my + slope * (v - mx));
}
export function evaluateReports(rows = disclosures.map((r) => r[2])) {
  return rows.slice(4).map((actual, i) => {
    const prior = rows.slice(0, i + 4);
    const error = (guess: number[]) =>
      avg(actual.map((v, j) => Math.abs(v - guess[j])));
    const estimate = nextReport(prior);
    return {
      estimate,
      ridge: error(estimate),
      last: error(prior.at(-1)!),
      season: error(prior.at(-4)!),
    };
  });
}
