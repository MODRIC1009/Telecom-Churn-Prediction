import policy from "./policy6.json";
import data from "./geo6.json";
import { Code } from "./catalog";
export function random(seed = 61) {
  return () =>
    ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) + 0.5) / 4294967296;
}
export function quant(x: number[], p: number) {
  const a = x.slice().sort((a, b) => a - b);
  return a[Math.floor((a.length - 1) * p)];
}
export function spatial(
  code: Code,
  year: number,
  demand: number,
  outage: number,
  sites: number,
) {
  const values = data[code];
  const points = values.map(([height, light, old, pop], i) => {
    const people = old + ((pop - old) * (year - 2010)) / 10;
    return {
      i,
      x: i % 24,
      z: Math.floor(i / 24),
      height,
      light,
      old,
      pop,
      people,
      load: (people * demand) / 100,
      served: 0,
      site: false,
      failed: false,
    };
  });
  const sum = (a: number[]) => a.reduce((x, y) => x + y, 0);
  const avg = sum(points.map((p) => p.people)) / 576;
  let s = 0,
    n = 0;
  for (const p of points)
    for (const j of [p.i + 1, p.i + 24])
      if (j < 576 && Math.abs(points[j].x - p.x) <= 1) {
        s += (p.people - avg) * (points[j].people - avg);
        n++;
      }
  const moran =
    (576 * s) / (n * sum(points.map((p) => (p.people - avg) ** 2)) || 1);
  const dist = (i: number, j: number) =>
    Math.hypot(points[i].x - points[j].x, points[i].z - points[j].z);
  const zones = points.map((p) =>
    points.filter((q) => dist(p.i, q.i) <= 2.3).map((q) => q.i),
  );
  const nodes: number[] = [];
  function add(i: number, failed = false) {
    const p = points[i];
    p.site = true;
    p.failed = failed;
    nodes.push(i);
    if (failed) return;
    const a = zones[i].map((k) => points[k]);
    const total = sum(a.map((q) => q.load - q.served));
    const factor = Math.min(1, 35000 / Math.max(1, total));
    for (const q of a) q.served += (q.load - q.served) * factor;
  }
  function next() {
    let best = 0,
      id = -1;
    for (const p of points)
      if (!p.site) {
        const gain = sum(
          zones[p.i].map((k) => points[k].load - points[k].served),
        );
        if (gain > best) {
          best = gain;
          id = p.i;
        }
      }
    return id;
  }
  // Freeze base sites before simulating failure and selecting repairs.
  for (let k = 0; k < 14; k++) {
    const i = next();
    if (i < 0) break;
    add(i);
  }
  const before = sum(points.map((p) => p.served));
  const original = nodes.splice(0);
  for (const p of points) p.served = 0;
  original.forEach((id, k) => add(id, k < outage));
  const impaired = sum(points.map((p) => p.served));
  for (let k = 0; k < sites; k++) {
    const i = next();
    if (i < 0) break;
    add(i);
  }
  const load = sum(points.map((p) => p.load)),
    after = sum(points.map((p) => p.served));
  const live = nodes.filter((i) => !points[i].failed);
  const nearest =
    sum(
      points.map(
        (p) => p.people * Math.min(...live.map((id) => dist(id, p.i))) * 3,
      ),
    ) / (avg * 576 || 1);
  return {
    points,
    nodes,
    load,
    before,
    after,
    impaired,
    moran,
    nearest,
    pop: avg * 576,
  };
}

export function arena(
  budget: number,
  months: number,
  value: number,
  human: number,
) {
  const draw = random();
  const states = Array.from({ length: 1500 }, () => ({
    risk: Math.floor(draw() * 3),
    kind: Math.floor(draw() * 3),
    events: Array.from({ length: months }, () => [draw(), draw()]),
  }));
  return ["Human", "Risk", "Thompson", "DQN", "None"].map((name) => {
    const sample = random(87);
    let spent = 0,
      net = 0,
      alive = 0;
    const posterior = policy.counts.map((r) =>
      r.map((c) => c.map((a) => a.slice())),
    );
    for (const s of states) {
      let r = s.risk,
        b = budget,
        stay = true;
      for (const [u, v] of s.events) {
        const segment = posterior[r][s.kind];
        const cost = [0, 1, 3],
          pay = [0, 2, 8];
        let a =
          name === "DQN"
            ? policy.policy[r][s.kind][b]
            : name === "Risk"
              ? r === 2
                ? 2
                : 0
              : name === "Human"
                ? human
                : 0;
        if (name === "Thompson") {
          const scores = segment.map(([no, yes], i) =>
            cost[i] > b
              ? -Infinity
              : beta(yes, no, sample) * (value + s.kind * 5) - pay[i],
          );
          a = scores.indexOf(Math.max(...scores));
        }
        if (cost[a] > b) a = 0;
        const p = Math.min(
          0.6,
          Math.max(
            0.005,
            [0.035, 0.12, 0.26][r] -
              [
                [0, 0.025, 0.065],
                [0, 0.095, 0.08],
                [0, -0.03, -0.05],
              ][s.kind][a],
          ),
        );
        b -= cost[a];
        spent += pay[a];
        stay = u > p;
        segment[a][Number(stay)]++;
        net += (stay ? value + 5 * s.kind : 0) - pay[a];
        if (!stay) break;
        r = Math.max(
          0,
          Math.min(
            2,
            r + Number(v > 0.66) - Number(v < 0.27) - Number(a === 2),
          ),
        );
      }
      alive += Number(stay);
    }
    return {
      name,
      net: net / states.length,
      spent,
      alive: alive / states.length,
    };
  });
}
function gamma(k: number, r: () => number) {
  const d = k - 1 / 3,
    c = 1 / Math.sqrt(9 * d);
  for (;;) {
    const x = Math.sqrt(-2 * Math.log(r())) * Math.cos(2 * Math.PI * r()),
      v = (1 + c * x) ** 3;
    if (v > 0 && Math.log(r()) < 0.5 * x * x + d * (1 - v + Math.log(v)))
      return d * v;
  }
}
function beta(a: number, b: number, r: () => number) {
  const x = gamma(a, r);
  return x / (x + gamma(b, r));
}
export function experiment(
  n: number,
  a: number,
  m: number,
  b: number,
  tests: number,
) {
  const rng = random(29),
    samples: number[] = [],
    boot: number[] = [];
  for (let i = 0; i < 4000; i++) {
    samples.push(beta(1 + b, 1 + m - b, rng) - beta(1 + a, 1 + n - a, rng));
    boot.push(binom(m, b / m, rng) / m - binom(n, a / n, rng) / n);
  }
  const delta = b / m - a / n,
    p = (a + b) / (n + m);
  const z = Math.abs(delta) / Math.sqrt(p * (1 - p) * (1 / n + 1 / m) || 1);
  const k = 1 / (1 + 0.2316419 * z);
  const prob = Math.min(
    1,
    ((2 * Math.exp((-z * z) / 2)) / Math.sqrt(2 * Math.PI)) *
      k *
      (0.31938153 +
        k *
          (-0.356563782 +
            k * (1.781477937 + k * (-1.821255978 + 1.330274429 * k)))),
  );
  return {
    delta,
    prob,
    corrected: Math.min(1, prob * tests),
    win: samples.filter((x) => x > 0).length / samples.length,
    lo: quant(boot, 0.025),
    hi: quant(boot, 0.975),
    needed: delta
      ? Math.ceil((2 * p * (1 - p) * (1.96 + 0.84) ** 2) / delta ** 2)
      : null,
  };
}
function binom(n: number, p: number, r: () => number) {
  if (p === 0 || p === 1) return n * p;
  const q = Math.log(1 - Math.min(p, 1 - p));
  let i = 0,
    j = 0;
  while ((i += 1 + Math.floor(Math.log(r()) / q)) <= n) j++;
  return p > 0.5 ? n - j : j;
}
export function forecast(
  price: number,
  competitor: number,
  retention: number,
  capital: number,
  acquisition: number,
  product: number,
  stress: number,
  share: number,
) {
  const rng = random(64),
    paths: number[][] = [],
    customers: number[] = [];
  for (let i = 0; i < 800; i++) {
    let users = share * 10000,
      profit = -capital * 1e6;
    const line = [];
    for (let year = 1; year <= 5; year++) {
      const shock = (rng() + rng() + rng() - 1.5) * 0.04;
      const loss = Math.min(
        0.7,
        Math.max(
          0.02,
          0.19 +
            (price - competitor) * 0.004 +
            stress * 0.003 -
            0.012 * Math.sqrt(retention) -
            0.012 * Math.sqrt(capital) -
            product * 0.003 +
            shock,
        ),
      );
      const adds = Math.min(
        1e6 - users,
        Math.max(
          0,
          ((500000 + product * 120000) / acquisition) *
            (1 + 0.02 * (competitor - price) - shock),
        ),
      );
      const next = users * (1 - loss) + adds;
      profit +=
        (((users + next) / 2) * (12 * (price - 16) - retention) -
          adds * acquisition -
          product * 100000) /
        1.08 ** year;
      line.push(profit / 1e6);
      users = next;
    }
    paths.push(line);
    customers.push(users);
  }
  const bands = Array.from({ length: 5 }, (_, i) =>
    [0.05, 0.5, 0.95].map((q) =>
      quant(
        paths.map((l) => l[i]),
        q,
      ),
    ),
  );
  return {
    bands,
    negative: paths.filter((x) => x[4] < 0).length / paths.length,
    share: quant(customers, 0.5) / 1e6,
  };
}
