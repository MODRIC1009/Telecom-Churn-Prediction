import model from "./model.json";
export type Row = Record<string, string>;
export const example: Row = {
  tenure: "6",
  MonthlyCharges: "88",
  TotalCharges: "528",
  SeniorCitizen: "0",
  Dependents: "No",
  Contract: "Month-to-month",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  TechSupport: "No",
  PaymentMethod: "Electronic check",
};
const { stats, levels, centers, bias, weights, means } = model.schema;
export function score(row: Row) {
  const values: number[] = [],
    keys: string[] = [];
  for (const [k, [mean, sd]] of Object.entries(stats)) {
    const v = Number(row[k]);
    if (
      !String(row[k] ?? "").trim() ||
      !Number.isFinite(v) ||
      v < 0 ||
      v > ({ tenure: 72, MonthlyCharges: 120, TotalCharges: 9000 }[k] ?? 0) ||
      (k === "tenure" && !Number.isInteger(v))
    )
      throw Error(k);
    values.push((v - mean) / sd);
    keys.push(k);
  }
  for (const [k, opts] of Object.entries(levels)) {
    if (!opts.includes(row[k])) throw Error(k);
    for (const v of opts) {
      values.push(Number(row[k] === v));
      keys.push(k);
    }
  }
  for (const k of ["OnlineSecurity", "TechSupport"])
    if ((row.InternetService === "No") !== (row[k] === "No internet service"))
      throw Error(k);
  const terms: Record<string, number> = {};
  let base = bias;
  values.forEach((x, i) => {
    base += weights[i] * means[i];
    terms[keys[i]] = (terms[keys[i]] || 0) + weights[i] * (x - means[i]);
  });
  const logit = base + Object.values(terms).reduce((a, b) => a + b, 0);
  const dist = centers.map((c) =>
    c.reduce((s, m, i) => s + (m - values[i]) ** 2, 0),
  );
  return {
    risk: 1 / (1 + Math.exp(-logit)),
    terms,
    values,
    logit,
    distance: Math.min(...dist),
    base,
    segment: 1 + dist.indexOf(Math.min(...dist)),
  };
}
export function campaign(
  n: number,
  budget: number,
  cost: number,
  effect: number,
  margin: number,
) {
  const contacts = Math.min(n, Math.floor(budget / cost)),
    spend = contacts * cost,
    saved = (contacts * effect) / 100,
    profit = saved * margin - spend;
  return {
    contacts,
    spend,
    saved,
    profit,
    roi: spend ? profit / spend : null,
    breakEven: cost / margin,
  };
}
