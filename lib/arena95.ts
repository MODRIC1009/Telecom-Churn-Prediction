import { Code } from "./catalog";
import world from "./world7.json";
import { random, quant } from "./research6";

export const quarters = 8,
  paths = 32;
export const setup95 = {
  price: 36,
  build: 100,
  contacts: 120,
  balance: 50,
  budget: 5000,
  limit: 250,
  ceiling: 2000,
  reserve: 10,
  risk: 50,
};
export type Move = typeof setup95;
export type Turn = { move: Move; note: string };
export type Game = { market: Code; seed: number; entry: boolean };
export function start95(g: Game) {
  return {
    users: g.entry
      ? [
          [0, 750, 750],
          [0, 750, 750],
        ]
      : [
          [500, 500, 500],
          [500, 500, 500],
        ],
    capacity: g.entry ? 0 : 1100,
    prices: [38, 34, 42],
    value: 0,
    q: 0,
  };
}
export type State95 = ReturnType<typeof start95>;
export const spend95 = (s: State95, d: Move) =>
  d.build * 18 + d.contacts * 6 + (!s.capacity && d.build ? 2600 : 0);
export function issues95(s: State95, d: Move) {
  const reasons: string[] = [];
  if (d.contacts > d.limit) reasons.push("contacts");
  if (d.contacts > s.users[0][0] + s.users[1][0]) reasons.push("eligible");
  if (d.build + s.capacity > d.ceiling) reasons.push("capacity");
  if (spend95(s, d) > (d.budget * (100 - d.reserve)) / 100)
    reasons.push("budget");
  return reasons;
}
export function advance95(
  g: Game,
  s: State95,
  d: Move,
  path: number,
  elasticity = 1,
) {
  if (issues95(s, d).length) throw Error("Infeasible plan");
  const rng = random(
    g.seed +
      path * 15731 +
      (s.q + 1) * 104729 +
      g.market.charCodeAt(0) * 3571 +
      g.market.charCodeAt(1) * 119,
  );
  // A fixed number of draws per turn preserves common market shocks across policies.
  const shock = (rng() - 0.5) * 0.8;
  const panel = world.data[g.market]["2025"];
  const density = Number(panel[3]) / Number(panel[4]);
  const capacity = s.capacity + d.build;
  const n = s.users[0][0] + s.users[1][0];
  const a = Math.max(
    d.contacts - s.users[1][0],
    Math.min(s.users[0][0], Math.round((d.contacts * d.balance) / 100)),
  );
  const calls = [a, d.contacts - a];
  const prices = [
    d.price,
    ...[1, 2].map((j) =>
      Math.max(
        26,
        Math.min(
          50,
          s.prices[j] +
            (s.users[0][j] + s.users[1][j] < 980 ? -2 : 1) +
            (s.prices[0] < 32 ? -1 : 0),
        ),
      ),
    ),
  ];
  const users = s.users.map((row) => [...row]);
  let left = 0,
    incoming = 0,
    blocked = 0;
  const proposed: number[][] = [];
  for (let group = 0; group < 2; group++) {
    const row = s.users[group];
    const appeal = prices.map((p, j) =>
      Math.exp(
        (j === 0
          ? shock +
            0.22 * (density - 1.5) -
            1.9 * Math.max(0, n / Math.max(1, capacity) - 0.75)
          : j === 1
            ? -0.22
            : 0.28) -
          (p - 38) * elasticity * (group === 0 ? 0.095 : 0.045),
      ),
    );
    if (!capacity) appeal[0] = 0;
    for (let from = 0; from < 3; from++) {
      const base = appeal.map((x, i) => x * (i === from ? 3 : 1));
      for (let i = 0; i < row[from]; i++) {
        const r = rng();
        if (r >= 0.32) continue;
        const t =
          base[0] *
          (from === 0 && i < calls[group] ? (group === 0 ? 2.1 : 1.45) : 1);
        const roll = (r / 0.32) * (t + base[1] + base[2]);
        const to = roll < t ? 0 : roll < t + base[1] ? 1 : 2;
        if (to === from) continue;
        if (to === 0) {
          proposed.push([group, from]);
          continue;
        }
        users[group][from]--;
        users[group][to]++;
        if (!from) left++;
      }
    }
  }
  // Randomize admission order so the first segment never has systematic priority.
  for (let i = proposed.length - 1; i >= 0; i--) {
    const j = Math.floor(rng() * (i + 1)),
      [group, from] = proposed[j];
    proposed[j] = proposed[i];
    if (n - left + incoming >= capacity) {
      blocked++;
      continue;
    }
    users[group][from]--;
    users[group][0]++;
    incoming++;
  }
  const counts = prices.map((_, j) => users[0][j] + users[1][j]);
  const spend = spend95(s, d),
    revenue = counts[0] * d.price * 3;
  const cost = 48 * counts[0] + capacity * 3 + spend;
  const cash = revenue - cost,
    discounted = cash / 1.02 ** (s.q + 1);
  const clv = n
    ? Array.from(
        { length: 12 },
        (_, i) => 3 * (d.price - 16) * ((1 - left / n) / 1.02) ** (i + 1),
      ).reduce((a, b) => a + b, 0)
    : null;
  const rates = calls.map((x, j) => (s.users[j][0] ? x / s.users[j][0] : null));
  const gap =
    rates[0] === null || rates[1] === null
      ? null
      : Math.abs(rates[0] - rates[1]);
  return {
    state: { users, capacity, prices, value: s.value + discounted, q: s.q + 1 },
    counts,
    incoming,
    left,
    blocked,
    cash,
    revenue,
    cost,
    spend,
    discounted,
    clv,
    rates,
    gap,
    calls,
    shock,
  };
}
export function baseline95(s: State95, d: Move, rule: boolean): Move {
  const cash = (d.budget * (100 - d.reserve)) / 100;
  const n = s.users[0][0] + s.users[1][0];
  const room = Math.max(0, d.ceiling - s.capacity);
  const build =
    rule && (!s.capacity || n >= 0.8 * s.capacity)
      ? Math.max(
          0,
          Math.min(
            room,
            s.capacity ? 100 : 300,
            Math.floor((cash - (s.capacity ? 0 : 2600)) / 18),
          ),
        )
      : 0;
  const contacts = rule
    ? Math.min(
        d.limit,
        Math.floor(n * 0.1),
        Math.floor((cash - build * 18 - (!s.capacity && build ? 2600 : 0)) / 6),
      )
    : 0;
  return {
    ...d,
    price: 38,
    contacts: Math.max(0, contacts),
    build,
    balance: 50,
  };
}
export function replay95(
  g: Game,
  turns: Turn[],
  path = 0,
  policy = 0,
  elasticity = 1,
) {
  let s = start95(g);
  return turns.map(({ move }) => {
    const d = policy ? baseline95(s, move, policy === 2) : move;
    const result = advance95(g, s, d, path, elasticity);
    s = result.state;
    return result;
  });
}
function summary(values: number[]) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return {
    mean,
    low: quant(values, 0.1),
    high: quant(values, 0.9),
    loss: values.filter((v) => v < 0).length / values.length,
  };
}
export function field95(g: Game, turns: Turn[]) {
  return Array.from({ length: paths }, (_, path) =>
    [0, 1, 2].map((policy) => {
      let s = start95(g);
      for (const { move } of turns) {
        // Each path has its own eligible pool. Unused contact funds are returned.
        const d = policy
          ? baseline95(s, move, policy === 2)
          : {
              ...move,
              contacts: Math.min(move.contacts, s.users[0][0] + s.users[1][0]),
            };
        s = advance95(g, s, d, path).state;
      }
      return s;
    }),
  );
}
export function evaluate95(g: Game, field: State95[][], d: Move) {
  const values = field.map((states, path) =>
    states.map((s, i) => {
      const plan = i
        ? baseline95(s, d, i === 2)
        : {
            ...d,
            contacts: Math.min(d.contacts, s.users[0][0] + s.users[1][0]),
          };
      return advance95(g, s, plan, path).state.value;
    }),
  );
  const policies = [0, 1, 2].map((i) => summary(values.map((row) => row[i])));
  const regret = summary(values.map((row) => Math.max(...row) - row[0])).mean;
  return { policies, regret, values };
}
// Compare a small, explicit grid. Rank incremental value against the same path history.
export function optimize95(g: Game, field: State95[][], d: Move) {
  const s = field[0][0];
  const options = [];
  for (const price of [32, 38, 44])
    for (const build of s.capacity ? [0, 100, 200] : [0, 100, 200, 300])
      for (const contacts of [0, 100, 200]) {
        const move = { ...d, price, build, contacts, balance: 50 };
        if (issues95(s, move).length) continue;
        const results = field.map(
          ([state], path) =>
            advance95(
              g,
              state,
              {
                ...move,
                contacts: Math.min(
                  contacts,
                  state.users[0][0] + state.users[1][0],
                ),
              },
              path,
            ).discounted,
        );
        const { mean, low } = summary(results);
        options.push({
          move,
          mean,
          low,
          score: mean + ((low - mean) * d.risk) / 100,
        });
      }
  return options.sort((a, b) => b.score - a.score);
}
