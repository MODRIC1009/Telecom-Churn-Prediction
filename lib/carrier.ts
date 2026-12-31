import Papa from "papaparse";
import { Code, codes, networks } from "./catalog";

const fields = [
  "token",
  "market",
  "provider",
  "snapshot",
  "tenure_months",
  "spend_30d",
  "gb_30d",
  "tickets_30d",
  "churn_30d",
];
const day = 86400000;
type RecordRow = { row: number; date: number; x: number[]; y: number | null };
const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));

export function carrierStudy(csv: string, now = Date.now()) {
  const parsed = Papa.parse<string[]>(csv, { skipEmptyLines: "greedy" });
  const [headers, ...body] = parsed.data;
  if (
    parsed.errors.length ||
    JSON.stringify(headers) !== JSON.stringify(fields) ||
    !body.length ||
    body.length > 20000
  )
    throw Error("Use the template columns in order and up to 20,000 records.");
  const [, market, provider] = body[0];
  if (
    !codes.includes(market as Code) ||
    !networks[market as Code].some(([name]) => name === provider)
  )
    throw Error("Use a directory market code and provider name.");
  const seen = new Set<string>();
  const rows = body.map((r, i): RecordRow => {
    const [id, c, p, snapshot] = r;
    const date = Date.parse(snapshot + "T00:00:00Z");
    const values = r.slice(4, 8);
    if (
      r.length !== fields.length ||
      !/^anon_[a-z0-9]{8,40}$/.test(id) ||
      seen.has(id) ||
      c !== market ||
      p !== provider ||
      !Number.isFinite(date) ||
      new Date(date).toISOString().slice(0, 10) !== snapshot ||
      date > now ||
      values.some((v) => !/^\d{1,8}(\.\d{1,6})?$/.test(v)) ||
      !Number.isInteger(+r[4]) ||
      !Number.isInteger(+r[7]) ||
      !["", "0", "1"].includes(r[8])
    )
      throw Error(
        "Invalid record " +
          (i + 1) +
          ". Check token, provider, date, features and outcome.",
      );
    seen.add(id);
    return {
      row: i + 1,
      date,
      x: values.map((v) => Math.log1p(+v)),
      y: r[8] === "" ? null : +r[8],
    };
  });
  const labeled = rows.filter((r) => r.y !== null),
    pending = rows.filter((r) => r.y === null);
  const dates = Array.from(new Set(labeled.map((r) => r.date))).sort(
    (a, b) => a - b,
  );
  const last = dates.at(-1)!;
  if (
    dates.length < 2 ||
    last - dates.at(-2)! < 30 * day ||
    last + 30 * day > now ||
    pending.some((r) => r.date < last + 30 * day)
  )
    throw Error(
      "Allow 30 days between training, test and scoring snapshots. Test outcomes must be complete.",
    );
  const train = labeled.filter((r) => r.date < last),
    test = labeled.filter((r) => r.date === last);
  const count = (a: RecordRow[]) => a.filter((r) => r.y === 1).length;
  for (const group of [train, test])
    if (
      group.length < 100 ||
      Math.min(count(group), group.length - count(group)) < 10
    )
      throw Error(
        "Training and test each require 100+ rows and at least 10 of each outcome.",
      );
  const mean = train[0].x.map(
    (_, j) => train.reduce((s, r) => s + r.x[j], 0) / train.length,
  );
  const sd = mean.map((m, j) =>
    Math.sqrt(train.reduce((s, r) => s + (r.x[j] - m) ** 2, 0) / train.length),
  );
  for (const r of rows)
    r.x = [
      1,
      ...r.x.map((v, j) =>
        sd[j] < 1e-8 ? 0 : Math.max(-5, Math.min(5, (v - mean[j]) / sd[j])),
      ),
    ];
  const base = count(train) / train.length;
  const w = [Math.log(base / (1 - base)), 0, 0, 0, 0];
  const score = (r: RecordRow) =>
    sigmoid(w.reduce((s, v, j) => s + v * r.x[j], 0));
  // Full-batch logistic regression. The intercept is unpenalized.
  for (let k = 0; k < 200; k++) {
    const grad = w.map(() => 0);
    for (const r of train) {
      const e = score(r) - r.y!;
      for (let j = 0; j < w.length; j++) grad[j] += e * r.x[j];
    }
    for (let j = 0; j < w.length; j++)
      w[j] -= 0.6 * (grad[j] / train.length + (j ? 0.01 * w[j] : 0));
  }
  const ranked = test
    .map((r) => ({ s: score(r), y: r.y! }))
    .sort((a, b) => a.s - b.s);
  let wins = 0,
    neg = 0;
  for (let i = 0; i < ranked.length;) {
    let end = i,
      positives = 0;
    while (end < ranked.length && ranked[end].s === ranked[i].s)
      positives += ranked[end++].y;
    const negatives = end - i - positives;
    wins += positives * (neg + negatives / 2);
    neg += negatives;
    i = end;
  }
  const brier = (constant: boolean) =>
    ranked.reduce((sum, r) => sum + ((constant ? base : r.s) - r.y) ** 2, 0) /
    test.length;
  const report = {
    market,
    provider,
    training: train.length,
    testDate: new Date(last).toISOString().slice(0, 10),
    tested: test.length,
    events: count(test),
    auc: wins / (neg * count(test)),
    brier: brier(false),
    baseline: brier(true),
    observed: count(test) / test.length,
    predicted: ranked.reduce((s, r) => s + r.s, 0) / test.length,
  };
  return {
    report,
    scores: pending.map((r) => ({ record: r.row, risk_30d: score(r) })),
  };
}

export function syntheticCarrier(market: Code, provider: string) {
  return Papa.unparse([
    fields,
    ...Array.from({ length: 320 }, (_, i) => [
      "anon_" + String(i).padStart(8, "0"),
      market,
      provider,
      ["2023-01-01", "2023-04-01", "2023-07-01"][Math.floor(i / 150)],
      1 + (i % 60),
      20 + (i % 73),
      i % 17,
      i % 5,
      i >= 300 ? "" : Number(i % 11 === 0 || (i % 5 === 4 && i % 3 !== 0)),
    ]),
  ]);
}
