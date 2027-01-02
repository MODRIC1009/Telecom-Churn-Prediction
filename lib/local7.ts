import { random } from "./research6";
export function compareLocal(
  rows: Record<string, unknown>[],
  features: string[],
  label: string,
) {
  const input = rows
    .map((r) => ({
      x: features.map((k) => (r[k] === null ? NaN : Number(r[k]))),
      y: Number(r[label]),
      raw: r[label],
    }))
    .filter((r) => r.raw != null && [0, 1].includes(r.y));
  if (input.length < 100 || input.length !== rows.length)
    throw Error("Choose a complete binary 0/1 outcome. Minimum 100 records.");
  const rng = random(7);
  for (let i = input.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [input[i], input[j]] = [input[j], input[i]];
  }
  const cut = Math.floor(input.length * 0.75),
    train = input.slice(0, cut),
    test = input.slice(cut);
  if (
    [train, test].some(
      (s) => !s.some((r) => r.y === 1) || !s.some((r) => r.y === 0),
    )
  )
    throw Error("Both partitions need events and non-events.");
  const spec = features
    .map((k, j) => {
      const a = train.map((r) => r.x[j]).filter(Number.isFinite),
        mean = a.reduce((s, v) => s + v, 0) / a.length;
      const sd = Math.sqrt(
        a.reduce((s, v) => s + (v - mean) ** 2, 0) / a.length,
      );
      const leaking =
        train.every((r) => r.x[j] === r.y) ||
        train.every((r) => r.x[j] === 1 - r.y);
      return { k, j, sd, mean, leaking };
    })
    .filter((s) => !s.leaking && s.sd > 0 && Number.isFinite(s.sd));
  if (!spec.length)
    throw Error(
      "No usable features after excluding constants and direct label copies.",
    );
  function design(r: (typeof input)[number]) {
    return [
      1,
      ...spec.map(({ j, mean, sd }) =>
        Number.isFinite(r.x[j])
          ? Math.max(-5, Math.min(5, (r.x[j] - mean) / sd))
          : 0,
      ),
    ];
  }
  const x = train.map(design),
    w = x[0].map(() => 0);
  const avg = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
  const rate = avg(train.map((r) => r.y));
  const p = (row: number[]) =>
    1 / (1 + Math.exp(-row.reduce((s, v, k) => s + v * w[k], 0)));
  for (let e = 0; e < 24; e++) {
    const grad = w.map(() => 0);
    for (let i = 0; i < x.length; i++) {
      const err = p(x[i]) - train[i].y;
      for (let j = 0; j < w.length; j++) grad[j] += err * x[i][j];
    }
    for (let k = 0; k < w.length; k++)
      w[k] -= 0.35 * (grad[k] / x.length + (k ? 0.01 * w[k] : 0));
  }
  let best = Infinity,
    stump = (a: number[]) => rate;
  for (let j = 1; j < w.length; j++)
    for (const threshold of [-1, -0.5, 0, 0.5, 1]) {
      const l = train.filter((r, i) => x[i][j] <= threshold),
        r = train.filter((r, i) => x[i][j] > threshold);
      if (Math.min(l.length, r.length) < 10) continue;
      const low = avg(l.map((v) => v.y)),
        high = avg(r.map((v) => v.y));
      const loss = l.length * low * (1 - low) + r.length * high * (1 - high);
      if (loss < best) {
        best = loss;
        stump = (row) => (row[j] <= threshold ? low : high);
      }
    }
  const models = [
    ["Baseline", () => rate],
    ["Logistic", p],
    ["Stump", stump],
  ] as const;
  const report = models
    .map(([name, fn]) => {
      const ranked = test
        .map((r) => ({ p: fn(design(r)), y: r.y }))
        .sort((a, b) => b.p - a.p);
      return {
        name,
        brier: avg(ranked.map((r) => (r.p - r.y) ** 2)),
        top: avg(ranked.slice(0, Math.ceil(test.length / 5)).map((v) => v.y)),
      };
    })
    .sort((a, b) => a.brier - b.brier);
  return {
    report,
    train: train.length,
    test: test.length,
    features: spec.map((s) => s.k),
    label,
    missing: input.reduce(
      (n, r) => n + r.x.filter((v) => !Number.isFinite(v)).length,
      0,
    ),
  };
}
