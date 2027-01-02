import { Code, codes } from "./catalog";
import { initial85, read85, Scenario } from "./universe85";
import { setup95, Turn, Move, start95, advance95, issues95 } from "./arena95";
import { initial95, readLayout95, Layout95 } from "./studio95";
import type { Request8 } from "./oracle8";

export const stops10 = [
  "oracle",
  "universe",
  "scientist",
  "arena",
  "workspace",
];
export const paths10 = [
  [0, 1, 2, 3, 4],
  [2, 0, 1, 3, 4],
  [1, 3, 2, 0, 4],
];
export type Science10 = {
  tab: number;
  idx: number;
  cut: number;
  cost: number;
  contactCost: number;
  drop: number;
  nominal: number;
  run: number;
};
export type Game10 = {
  seed: number;
  entry: boolean;
  turns: Turn[];
  move: Move;
  note: string;
};
export type Case10 = {
  schema: "gulfsignal/10.0";
  journey: number;
  step: number;
  market: Code;
  oracle: Request8;
  universe: Scenario;
  scientist: Science10;
  arena: Game10;
  workspace: Layout95;
};
export function newCase10(market: Code, journey: number): Case10 {
  return {
    schema: "gulfsignal/10.0",
    journey,
    step: 0,
    market,
    oracle: {
      metric: 0,
      scope: [...codes],
      year: 2025,
      base: 2024,
      sort: "level",
    },
    universe: { ...initial85 },
    scientist: {
      tab: 0,
      idx: 2,
      cut: 50,
      cost: 4,
      contactCost: 1,
      drop: 2,
      nominal: 0.8,
      run: 0,
    },
    arena: {
      seed: 42,
      entry: false,
      move: { ...setup95 },
      turns: [],
      note: "",
    },
    workspace: {
      ...initial95,
      code: market,
      left: ["oracle", "scientist", "universe"][journey],
      right: journey === 0 ? "universe" : "arena",
    },
  };
}
export function route10(c: Case10) {
  return stops10[paths10[c.journey][c.step]];
}
export function evidence10(c: Case10) {
  const o = c.oracle;
  return [
    {
      id:
        o.metric >= 5
          ? ["i271mb_5GB_GNI", "i154_FBB5_GNI"][o.metric - 5]
          : [
              "IT.CEL.SETS.P2",
              "IT.NET.BBND.P2",
              "IT.NET.USER.ZS",
              "IT.CEL.SETS",
              "SP.POP.TOTL",
            ][o.metric],
      source: o.metric >= 5 ? "ITU" : "World Bank",
      period: o.sort === "change" ? [o.base, o.year] : [o.year],
      unit: [
        "subscriptions/100",
        "fixed/100",
        "% people",
        "subscriptions",
        "people",
        "% monthly GNI per capita",
        "% monthly GNI per capita",
      ][o.metric],
      limits: "National aggregates. Missing observations excluded.",
    },
    {
      id: "geo6/weather85",
      source: "WorldPop, NASA POWER and simulated sites",
      period:
        c.universe.month < 0 ? [c.universe.month === -2 ? 2010 : 2020] : [2020],
      weather: c.universe.weather === 3 ? "2024-04-16" : "preset",
      unit: "dBm, accounts, kWh/day",
      limits: "Illustrative radio model. No carrier measurements.",
    },
    {
      id: "scientist9",
      ...[
        {
          source: "IBM sample",
          period: null,
          unit: "AUC, Brier, ECE",
          limits:
            "Undated holdout. Exploratory paired bootstrap, no GCC inference.",
        },
        {
          source: "IBM sample",
          period: null,
          unit: "validation scores",
          limits: "Exploratory feature search.",
        },
        {
          source: "IBM sample, UCI and simulated shifts",
          period: null,
          unit: "AUC, score differences",
          limits: "Limited transfer features. No GCC inference.",
        },
        {
          source: "World Bank national panel",
          period: [2020, 2021, 2022, 2023, 2024, 2025],
          unit: "forecast errors and interval coverage",
          limits: "Pooled validation cannot guarantee country coverage.",
        },
        {
          source: "Orange Belgium randomized trial",
          period: null,
          unit: "churn rate difference",
          limits: "Trial estimates cannot establish GCC effects.",
        },
        {
          source: "IBM, UCI, World Bank and Orange Belgium",
          period: null,
          unit: "study-specific metrics",
          limits: "Separate populations and targets.",
        },
      ][c.scientist.tab],
    },
    {
      id: "arena95",
      source: "IT.CEL.SETS / SP.POP.TOTL and simulated agents",
      period: [2025],
      unit: "fictional units, quarters",
      limits:
        "32 simulated paths. P10 and P90 are scenario percentiles. No causal estimate.",
    },
    {
      id: "studio95",
      source: "Local layout",
      period: null,
      unit: "%, vh",
      limits: "Independent pane edits are not saved in this scenario.",
    },
  ];
}
function check(ok: unknown) {
  if (!ok) throw Error("Invalid scenario");
}
function shape(v: object, ref: object) {
  check(
    v &&
      typeof v === "object" &&
      !Array.isArray(v) &&
      Object.keys(v).length === Object.keys(ref).length &&
      Object.keys(ref).every((k) => Object.hasOwn(v, k)),
  );
}
function range(n: number, a: number, b: number, step = 1) {
  check(Number.isInteger(n) && n >= a && n <= b && (n - a) % step === 0);
}
function validMove(d: Move) {
  shape(d, setup95);
  range(d.price, 26, 50);
  range(d.build, 0, 500, 25);
  range(d.contacts, 0, 600);
  range(d.balance, 0, 100, 5);
  range(d.budget, 0, 20000, 250);
  range(d.limit, 0, 600, 10);
  range(d.ceiling, 0, 3000, 100);
  range(d.reserve, 0, 80, 5);
  range(d.risk, 0, 100, 5);
}
export function readCase10(raw: string): Case10 {
  check(raw.length <= 65536);
  const file = JSON.parse(raw);
  shape(file, { scenario: 0, evidence: 0 });
  const c: Case10 = file.scenario,
    b = newCase10("ARE", 0);
  shape(c, b);
  check(c.schema === b.schema && codes.includes(c.market));
  range(c.journey, 0, 2);
  range(c.step, 0, 4);
  const o = c.oracle;
  shape(o, b.oracle);
  range(o.metric, 0, 6);
  range(o.year, 2000, 2025);
  range(o.base, 1999, o.year - 1);
  check(
    Array.isArray(o.scope) &&
      o.scope.length > 0 &&
      new Set(o.scope).size === o.scope.length &&
      o.scope.every((k) => codes.includes(k)),
  );
  check(o.sort === "level" || (o.sort === "change" && o.base >= 2000));
  if (o.metric >= 5) check(o.year === 2025 && o.sort === "level");
  shape(c.universe, initial85);
  const restored = read85(
    new URLSearchParams(
      Object.entries(c.universe).map(([k, v]) => [k, String(v)]),
    ),
  );
  for (const k of Object.keys(initial85) as (keyof Scenario)[])
    check(c.universe[k] === restored[k]);
  const r = c.scientist;
  shape(r, b.scientist);
  range(r.tab, 0, 5);
  range(r.idx, 0, 4);
  range(r.cut, 5, 95, 5);
  range(r.cost, 1, 20);
  range(r.contactCost * 4, 0, 20);
  range(r.drop, 0, 3);
  range(r.run, 0, 15);
  check([0.5, 0.8, 0.95].includes(r.nominal));
  const a = c.arena;
  shape(a, b.arena);
  range(a.seed, 1, 9999);
  check(
    typeof a.entry === "boolean" &&
      Array.isArray(a.turns) &&
      a.turns.length <= 8,
  );
  const g = { market: c.market, seed: a.seed, entry: a.entry };
  let state = start95(g);
  for (const [i, t] of [...a.turns, { move: a.move, note: a.note }].entries()) {
    shape(t, { move: 0, note: 0 });
    check(typeof t.note === "string" && t.note.length <= 120);
    validMove(t.move);
    if (i) check(t.move.ceiling === a.turns[0].move.ceiling);
    if (i < a.turns.length) {
      check(!issues95(state, t.move).length);
      state = advance95(g, state, t.move, 0).state;
    }
  }
  if (a.turns.length === 8)
    check(
      JSON.stringify(a.turns[7]) ===
        JSON.stringify({ move: a.move, note: a.note }),
    );
  c.workspace = readLayout95(c.workspace);
  check(JSON.stringify(file.evidence) === JSON.stringify(evidence10(c)));
  return c;
}
export function encode10(c: Case10) {
  return JSON.stringify({ scenario: c, evidence: evidence10(c) }, null, 2);
}
declare global {
  interface Window {
    gsCase10?: Case10;
  }
}
export function active10() {
  if (typeof window === "undefined") return;
  const p = new URLSearchParams(location.hash.split("?")[1]);
  if (p.get("case") !== "10") return;
  if (window.self === window.top) return window.gsCase10;
  try {
    const parent = window.parent.gsCase10;
    if (parent && parent.market === p.get("market")) return parent;
  } catch {}
}
export function record10<
  K extends "arena" | "universe" | "oracle" | "scientist" | "workspace",
>(key: K, value: Case10[K], market?: Code) {
  const c = active10();
  if (!c || window.self !== window.top) return;
  if (market && market !== c.market) {
    c.market = market;
    c.workspace = { ...c.workspace, code: market };
  }
  c[key] = value;
  if (key === "universe" && !c.arena.turns.length)
    c.arena = { ...c.arena, seed: c.universe.seed };
  window.dispatchEvent(new Event("case10"));
}
