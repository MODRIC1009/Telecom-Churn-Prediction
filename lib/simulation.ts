export function randomStream(seed = 42) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}
export function simulate(
  hazard: number,
  lift: number,
  margin: number,
  cost: number,
  budget: number,
  months: number,
  uncertainty: number,
) {
  const people = Math.min(50000, Math.floor(budget / cost)),
    rng = randomStream();
  const draws = Array.from({ length: months }, () => [] as number[]);
  for (let trial = 0; trial < 2000; trial++) {
    const churn = Math.max(
      0,
      Math.min(1, (hazard + (rng() + rng() + rng() - 1.5) * uncertainty) / 100),
    );
    const effect = (lift + (rng() + rng() + rng() - 1.5) * uncertainty) / 100;
    let profit = -cost * people,
      base = 1,
      offer = 1;
    for (let j = 0; j < months; j++) {
      base *= 1 - churn;
      offer *= 1 - Math.min(1, Math.max(0, churn - effect));
      profit +=
        ((offer - base) * margin * people) / Math.pow(1.08, (j + 1) / 12);
      draws[j].push(profit);
    }
  }
  const bands = draws.map((a, i) => {
    a.sort((a, b) => a - b);
    return {
      month: i + 1,
      low: Math.round(a[100]),
      mid: Math.round(a[1000]),
      high: Math.round(a[1899]),
      loss: a.filter((v) => v < 0).length / a.length,
    };
  });
  return { people, bands, last: bands[months - 1] };
}
export function experiment() {
  const rng = randomStream(161);
  const data = Array.from({ length: 12000 }, () => {
    const risk = rng(),
      x = rng(),
      arm = Number(rng() < 0.5),
      saved = Number(rng() < 0.85 - 0.62 * risk + arm * (0.22 * x - 0.065));
    return { risk, group: Math.floor(x * 6), arm, saved };
  });
  const train = data.slice(0, 6000),
    test = data.slice(6000);
  const gain = (r: typeof data) =>
    r.reduce((n, v) => n + (v.arm ? 2 : -2) * v.saved, 0);
  const est = Array.from({ length: 6 }, (_, g) => {
    const rows = train.filter((r) => r.group === g);
    return gain(rows) / rows.length;
  });
  const order = [
    test.slice().sort((a, b) => est[b.group] - est[a.group]),
    test.slice().sort((a, b) => b.risk - a.risk),
  ];
  const total = gain(test);
  return Array.from({ length: 11 }, (_, i) => ({
    share: i * 10,
    target: gain(order[0].slice(0, i * 600)),
    risk: gain(order[1].slice(0, i * 600)),
    uniform: (total * i) / 10,
  }));
}
export function policy(bins: number[], events: number[], cut: number) {
  const sum = (a: number[]) => a.reduce((s, v) => s + v, 0);
  const tp = sum(events.slice(cut)),
    alert = sum(bins.slice(cut)),
    fp = alert - tp,
    fn = sum(events) - tp,
    tn = sum(bins) - alert - fn;
  return {
    tp,
    fp,
    fn,
    tn,
    precision: tp / Math.max(1, alert),
    recall: tp / Math.max(1, tp + fn),
    f1: (2 * tp) / Math.max(1, 2 * tp + fp + fn),
  };
}
export function outlook(a: number[], h: number) {
  const n = a.length;
  function forecast(v: number[], k: number, m: number) {
    const last = v[v.length - 1];
    if (m === 0) return last;
    if (m === 1) return last + (k * (last - v[v.length - 4])) / 3;
    let level = v[0],
      trend = v[1] - v[0];
    for (const y of v.slice(1)) {
      const old = level;
      level = 0.6 * y + 0.4 * (level + 0.85 * trend);
      trend = 0.3 * (level - old) + 0.7 * 0.85 * trend;
    }
    return level + (trend * 0.85 * (1 - 0.85 ** k)) / 0.15;
  }
  if (n < 8) return [];
  return [0, 1, 2].map((m) => {
    const errors = Array.from({ length: n - 5 }, (_, i) =>
      Math.abs(a[i + 5] - forecast(a.slice(0, i + 5), 1, m)),
    );
    return {
      mae: errors.reduce((s, v) => s + v, 0) / errors.length,
      n: errors.length,
      prediction: Math.max(0, forecast(a, h, m)),
    };
  });
}
