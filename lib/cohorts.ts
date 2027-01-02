import { Code } from "./catalog";
import data from "./market.json";
import { example, score } from "./score";
import champion from "../public/champion.json";

export function scenario(
  c: Code,
  rolling: number,
  fee: number,
  seed: number,
  size = 1200,
) {
  const [mobile, fixed, , , population] = data.panel[c]["2025"];
  const lines = Number(mobile) / Number(population),
    broad = Number(fixed) / Number(population);
  const share = Math.min(0.95, 0.42 + broad);
  let s = seed;
  const draw = () =>
    (s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296;
  const bins = Array(10).fill(0) as number[];
  const rows = [];
  let sum = 0,
    base = 0;
  for (let i = 0; i < size; i++) {
    const internet = draw() < share,
      fibre = draw() < 0.6,
      monthly = draw() < rolling / 100;
    const tenure = 1 + Math.floor(72 * draw()),
      charge = Math.max(
        18,
        Math.min(
          119,
          Math.round(
            (internet ? 52 : 22) +
              20 * draw() +
              8 * (lines - 1) +
              (internet && fibre ? 14 : 0) +
              fee,
          ),
        ),
      );
    const annual = draw(),
      security = draw(),
      support = draw();
    const row = {
      ...example,
      tenure: String(tenure),
      MonthlyCharges: String(charge),
      TotalCharges: String(tenure * charge),
      Contract: monthly
        ? "Month-to-month"
        : annual < 0.5
          ? "One year"
          : "Two year",
      InternetService: internet ? (fibre ? "Fiber optic" : "DSL") : "No",
      OnlineSecurity: internet
        ? security < 0.4
          ? "Yes"
          : "No"
        : "No internet service",
      TechSupport: internet
        ? support < 0.4
          ? "Yes"
          : "No"
        : "No internet service",
      SeniorCitizen: draw() < 0.16 ? "1" : "0",
      Dependents: draw() < 0.32 ? "Yes" : "No",
      PaymentMethod: draw() < 0.5 ? "Electronic check" : "Mailed check",
    };
    const q = score(row);
    const p =
      1 /
      (1 +
        Math.exp(
          -q.values.reduce(
            (a, x, j) => a + x * champion.weights[j],
            champion.bias,
          ),
        ));
    sum += p;
    base += q.risk;
    bins[Math.min(9, Math.floor(p * 10))]++;
    rows.push(
      [
        c,
        "synthetic",
        tenure,
        charge,
        row.Contract,
        row.InternetService,
        p.toFixed(6),
        q.risk.toFixed(6),
      ].join(","),
    );
  }
  return {
    rows,
    bins,
    risk: sum / size,
    baseline: base / size,
    share,
    lines,
    broad,
  };
}
