import { random } from "./research6";
import { Code } from "./catalog";
import panel from "./market.json";
export const brand = ["Tide", "Ember", "Lumen"];
export const colors = ["#19b6a4", "#ed9544", "#6387ff"];
export function economy(code: Code, settings: number[]) {
  const [discount, capex, ads, loyalty, launch, seed, react] = settings;
  const r = random(seed + code.charCodeAt(0) * 100 + code.charCodeAt(1));
  const scale =
    Number(panel.panel[code]["2025"][0]) / Number(panel.panel[code]["2025"][4]);
  const price = [38, 34, 42],
    quality = [0.78, 0.68, 0.83],
    invest = [capex, 5, 8],
    marketing = [ads, 4, 6],
    ret = [loyalty, 3, 5];
  const users = Array.from({ length: 3000 }, (_, i) => ({
    op: i % 3,
    sensitivity: 0.4 + 1.4 * r(),
    preference: r(),
    lock: Math.floor(r() * 9),
  }));
  const profit = [0, 0, 0],
    start = [...price];
  let counts = [1000, 1000, 1000];
  return Array.from({ length: 61 }, (_, m) => {
    const prev = counts.slice(),
      moves = Array.from({ length: 3 }, () => [0, 0, 0]);
    if (m > 0) {
      price[0] = start[0] * (1 - discount / 100);
      if (react && m % 3 === 1) {
        const past = price.slice();
        for (let j = 1; j < 3; j++) {
          // Simultaneous best response on a narrow price grid with logit demand.
          const utility = (p: number, k: number) =>
            Math.exp(2 * quality[k] - p * 0.085 + 0.05 * marketing[k]);
          const rival = past.reduce(
            (s, p, k) => s + (j === k ? 0 : utility(p, k)),
            0,
          );
          const payoff = (p: number) =>
            ((p - 16 - ret[j]) * utility(p, j)) / (rival + utility(p, j));
          price[j] = [past[j] - 2, past[j], past[j] + 2]
            .filter((p) => p >= 22 && p <= 52)
            .sort((a, b) => payoff(b) - payoff(a))[0];
          invest[j] = Math.min(
            12,
            Math.max(2, invest[j] + (prev[j] < 900 ? 1 : -0.25)),
          );
          marketing[j] = prev[j] < 950 ? 7 : 4;
          ret[j] = prev[j] < 800 ? 6 : 3;
        }
      }
      for (let j = 0; j < 3; j++)
        quality[j] = Math.max(
          0.25,
          Math.min(
            1,
            quality[j] +
              0.003 * (invest[j] - 5) -
              0.003 * ((prev[j] / 1000) * scale - 1.3),
          ),
        );
      for (const u of users) {
        const tick = r(),
          draw = r();
        if (u.lock > 0) {
          u.lock--;
          continue;
        }
        if (tick > 0.16) continue;
        const utility = price.map((p, j) =>
          Math.exp(
            (2 + 2 * u.preference) * quality[j] -
              u.sensitivity * p * 0.074 +
              0.065 * marketing[j] +
              (j === u.op ? 0.86 + 0.13 * ret[j] : 0) +
              (j === 0 && launch && m >= launch ? 0.32 : 0),
          ),
        );
        let roll = draw * utility.reduce((a, b) => a + b, 0);
        const target = utility.findIndex((v) => (roll -= v) <= 0);
        if (target >= 0 && target !== u.op) {
          moves[u.op][target]++;
          counts[u.op]--;
          counts[target]++;
          u.op = target;
          u.lock = 5;
        }
      }
    }
    return counts.map((n, j) => {
      const revenue = m ? n * price[j] : 0;
      if (m)
        profit[j] +=
          revenue -
          n * (16 + ret[j]) -
          (invest[j] + marketing[j]) * 590 -
          (j === 0 && m === launch ? 18000 : 0);
      return {
        name: brand[j],
        n,
        price: price[j],
        quality: quality[j],
        share: n / 3000,
        moves: moves[j],
        churn: moves[j].reduce((a, b) => a + b, 0) / (prev[j] || 1),
        profit: profit[j],
        revenue,
        investment: invest[j],
        ads: marketing[j],
        retention: ret[j],
      };
    });
  });
}

export function graph(
  seed: number,
  round: number,
  shock: number,
  links: number,
) {
  const r = random(seed),
    nodes = Array.from({ length: 72 }, (_, id) => ({
      id,
      x: r(),
      y: r(),
      z: r(),
      adj: [] as number[],
      team: id,
      central: 1 / 72,
      exit: -1,
    }));
  for (const n of nodes)
    for (const p of nodes.slice(0, n.id)) {
      if (
        r() <
        (Math.floor(p.id / 18) === Math.floor(n.id / 18) ? 0.24 : links / 100)
      ) {
        n.adj.push(p.id);
        p.adj.push(n.id);
      }
    }
  for (let i = 0; i < 18; i++) {
    const dangling = nodes.reduce(
      (s, v) => s + (v.adj.length ? 0 : v.central),
      0,
    );
    const next = nodes.map(
      (v) =>
        0.15 / 72 +
        0.85 *
          (dangling / 72 +
            v.adj.reduce(
              (s, k) => s + nodes[k].central / nodes[k].adj.length,
              0,
            )),
    );
    for (const v of nodes) {
      v.central = next[v.id];
      const votes = new Map<number, number>();
      for (const k of v.adj) {
        const g = nodes[k].team;
        votes.set(g, (votes.get(g) || 0) + 1);
      }
      v.team = [...votes].sort((a, b) => b[1] - a[1])[0]?.[0] ?? v.team;
    }
  }
  const order = nodes.slice().sort((a, b) => b.central - a.central);
  order[0].exit = 0;
  for (let t = 1; t <= round; t++) {
    for (const v of nodes) {
      const u = r(),
        hits = v.adj.filter(
          (k) => nodes[k].exit >= 0 && nodes[k].exit === t - 1,
        ).length;
      if (v.exit < 0 && u < 1 - (1 - shock / 100) ** hits) v.exit = t;
    }
  }
  return { nodes, order, teams: [...new Set(nodes.map((n) => n.team))] };
}

export function replay(at: number, incident: number, learn: boolean) {
  const rng = random(74),
    weights = [-3, 1, 1.5, 0.8],
    events = [],
    account = new Float64Array(256),
    losses: number[] = [];
  let error = 0,
    exits = 0,
    alarm = 0;
  for (let i = 1; i <= at; i++) {
    const id = Math.floor(rng() * 256),
      failed = i >= incident && i < incident + 400,
      drop = rng() < (failed ? 0.65 : 0.08) ? 1 : 0;
    const fee = rng(),
      lag = account[id],
      x = [1, fee, drop, lag];
    const p = 1 / (1 + Math.exp(-x.reduce((s, v, k) => s + weights[k] * v, 0)));
    const y = Number(
      rng() <
        1 /
          (1 +
            Math.exp(3.25 - fee * 1.1 - drop * 1.8 - lag - (failed ? 0.7 : 0))),
    );
    account[id] = 0.7 * lag + 0.3 * drop;
    if (learn) for (let k = 0; k < 4; k++) weights[k] += 0.045 * (y - p) * x[k];
    error += (p - y) ** 2;
    exits += y;
    alarm += Number(p > 0.45);
    if (i > at - 14) events.push({ i, id, p, y, failed, drop, lag });
    if (i % 50 === 0) losses.push(error / i);
  }
  return { events, weights, losses, alarm, exits, brier: error / at };
}
