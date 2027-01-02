import type { Code } from "./catalog";
import grid from "./geo6.json";
import layouts from "./siting7.json";
import { economy } from "./engine7";
import weather from "./weather85.json";

export const initial85 = {
  seed: 42,
  discount: 20,
  budget: 1,
  band: 1,
  bearing: 0,
  clutter: 1,
  weather: 0,
  capacity: 350,
  fail: 0,
  backup: 0,
  outage: 12,
  duration: 6,
  month: 14,
};
export type Scenario = typeof initial85;
export const bands = [700, 3500, 26000];
export const budgets = [3, 5, 7, 9, 12];
export const cities85 = {
  ARE: ["Dubai", "دبي"],
  SAU: ["Riyadh", "الرياض"],
  OMN: ["Muscat", "مسقط"],
  KWT: ["Kuwait City", "مدينة الكويت"],
  BHR: ["Manama", "المنامة"],
  QAT: ["Doha", "الدوحة"],
};
const bounds: Record<keyof Scenario, number[]> = {
  seed: [1, 99],
  discount: [0, 40],
  budget: [0, 4],
  band: [0, 2],
  bearing: [0, 119],
  clutter: [0, 1],
  weather: [0, 3],
  capacity: [100, 1000],
  fail: [-1, 11],
  backup: [0, 1],
  outage: [1, 55],
  duration: [1, 6],
  month: [-2, 60],
};
export function read85(params: URLSearchParams) {
  const s = { ...initial85 };
  for (const k of Object.keys(bounds) as (keyof Scenario)[]) {
    const v = Number(params.get(k)),
      [min, max] = bounds[k];
    if (params.has(k) && Number.isInteger(v) && v >= min && v <= max) s[k] = v;
  }
  if (s.fail >= budgets[s.budget]) s.fail = 0;
  return s;
}
export function link85(code: Code, s: Scenario) {
  return (
    "#universe?" +
    new URLSearchParams({
      market: code,
      ...Object.fromEntries(Object.entries(s).map(([k, v]) => [k, String(v)])),
    })
  );
}
export function plan85(code: Code, seed: number, discount: number) {
  return economy(code, [discount, 7, 4, 3, 12, seed, 1]);
}
export function site85(id: number) {
  return { x: 2 + 4 * (id % 6), y: 2 + 4 * Math.floor(id / 6), id };
}
export function loss85(km: number, mhz: number, off: number) {
  return (
    32.45 +
    20 * Math.log10(mhz) +
    28 * Math.log10(Math.max(0.25, km)) +
    Math.min(16, 12 * (off / 65) ** 2)
  );
}
export function field85(code: Code, s: Scenario) {
  const data = grid[code],
    sites = layouts[code][s.budget].MILP.sites.map(site85);
  const w = [
    { heat: 30, rain: 0 },
    { heat: 49, rain: 0 },
    { heat: 33, rain: 80 },
    weather[code],
  ][s.weather];
  const heat = Math.max(0, w.heat - 38);
  const capacity = Math.floor(s.capacity * (1 - heat * 0.012));
  const cells = data.map(([h, light, old, pop], i) => {
    const x = i % 24,
      y = Math.floor(i / 24);
    const signals = sites
      .map((st, j) => {
        const dx = x - st.x,
          dy = y - st.y,
          km = Math.hypot(dx, dy) * 3;
        const off =
          km === 0
            ? 0
            : Math.abs(
                (((Math.atan2(dx, -dy) * 180) / Math.PI - s.bearing + 420) %
                  120) -
                  60,
              );
        const siteH = Math.max(0, data[st.y * 24 + st.x][0]) + 40;
        let block = 0;
        for (let a = 1; a < 5; a++) {
          const t = a / 5;
          const [ridge, , , density] =
            data[Math.round(st.y + dy * t) * 24 + Math.round(st.x + dx * t)];
          const top =
            Math.max(0, ridge) +
            s.clutter * Math.min(35, Math.sqrt(density) * 0.12);
          block = Math.max(
            block,
            top - (siteH * (1 - t) + (Math.max(0, h) + 2) * t),
          );
        }
        const attenuation =
          Math.min(24, block * 0.36) +
          s.clutter * Math.min(11, Math.log1p(pop) * 0.8) +
          w.rain * [0.0003, 0.002, 0.015][s.band] * km;
        const db = 43 - loss85(km, bands[s.band], off) - attenuation;
        return { j, db };
      })
      .sort((a, b) => b.db - a.db);
    return { x, y, h, light, old, pop, signals };
  });
  return { sites, cells, capacity, heat, w };
}
export type Field85 = ReturnType<typeof field85>;
export function simulate85(f: Field85, s: Scenario, n: number) {
  const down =
    s.month >= s.outage && s.month < s.outage + s.duration ? s.fail : -1;
  const towers = f.sites.map((st, j) => ({
    ...st,
    j,
    active: j !== down,
    used: 0,
  }));
  const total = f.cells.reduce((v, p) => v + p.pop, 0);
  const exact = f.cells.map((p) => (p.pop * n) / total);
  const demand = exact.map(Math.floor);
  const left = n - demand.reduce((a, b) => a + b, 0);
  exact
    .map((x, i) => ({ i, fraction: x - demand[i] }))
    .sort((a, b) => b.fraction - a.fraction)
    .slice(0, left)
    .forEach(({ i }) => demand[i]++);
  let satellite = 0,
    handovers = 0,
    covered = 0;
  const cells = f.cells.map((p, i) => {
    const best = p.signals.find((a) => a.j !== down)!;
    const ok = best.db >= -105;
    if (ok) covered += demand[i];
    return { ...p, db: best.db, need: demand[i], served: 0, sat: 0, ok };
  });
  // First attach to the strongest available signal. Redistribute overflow only afterwards.
  for (let rank = 0; rank < towers.length; rank++) {
    for (const p of cells) {
      if (p.need === p.served) continue;
      const a = p.signals[rank];
      if (a.db < -105 || a.j === down) continue;
      const st = towers[a.j];
      const moved = Math.min(p.need - p.served, f.capacity - st.used);
      p.served += moved;
      st.used += moved;
      if (rank > 0) handovers += moved;
    }
  }
  const radio = towers.reduce((a, b) => a + b.used, 0);
  for (const p of cells) {
    p.sat = Math.min(p.need - p.served, 120 * s.backup - satellite);
    satellite += p.sat;
    p.served += p.sat;
  }
  const energy =
    24 *
    (towers.reduce(
      (v, st) =>
        v +
        (st.active
          ? (1.1 + (1.8 * st.used) / f.capacity) * (1 + f.heat * 0.015)
          : 0.08),
      0,
    ) +
      0.65 * s.backup);
  return {
    towers,
    cells,
    down,
    energy,
    satellite,
    handovers,
    covered,
    radio,
    n,
    served: radio + satellite,
    lost: n - radio - satellite,
  };
}
export type Snapshot85 = ReturnType<typeof simulate85>;
export function shade85(
  p: Snapshot85["cells"][number],
  month: number,
  layer: number,
) {
  if (month < 0) {
    const pop = month === -2 ? p.old : p.pop;
    return pop
      ? ["#154465", "#186585", "#13898c", "#36b995", "#ffcf75"][
          Math.min(4, Math.floor(Math.log10(pop + 1)))
        ]
      : "#0b233d";
  }
  if (layer === 1)
    return p.db < -105
      ? "#382749"
      : p.db < -95
        ? "#784e7b"
        : p.db < -85
          ? "#146e9a"
          : p.db < -70
            ? "#159c99"
            : "#66e4bb";
  if (!p.need) return p.h <= 0 ? "#0b233d" : "#173750";
  return p.served < p.need
    ? p.served
      ? "#ffa450"
      : "#ef6274"
    : p.sat
      ? "#9e8cff"
      : "#24c8ac";
}
