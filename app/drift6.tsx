import Papa from "papaparse";
import { useState } from "react";
import { random } from "../lib/research6";
import { Stats, Slider } from "./five";
import { useT, num, pct, download } from "./common";
type R = { risk: number; shadow: number; y: number };
export function measures(a: R[], b: R[]) {
  const bin = (s: R[]) => {
    const z = Array(10).fill(0) as number[];
    for (const r of s) z[Math.min(9, Math.floor(10 * r.risk))]++;
    return z.map((x) => (x + 0.5) / (s.length + 5));
  };
  const p = bin(a),
    q = bin(b);
  let psi = 0,
    js = 0,
    w = 0,
    c = 0;
  for (let i = 0; i < 10; i++) {
    const u = p[i],
      v = q[i],
      m = (u + v) / 2;
    psi += (u - v) * Math.log(u / v);
    js += (u * Math.log2(u / m) + v * Math.log2(v / m)) / 2;
    c += u - v;
    w += Math.abs(c) / 10;
  }
  const avg = (s: R[], fn: (r: R) => number) =>
    s.reduce((t, r) => t + fn(r), 0) / s.length;
  const gap = (s: R[]) => Math.abs(avg(s, (r) => r.risk - r.y));
  const brier = (s: R[]) => avg(s, (r) => (r.risk - r.y) ** 2);
  return {
    psi,
    js,
    w,
    p,
    q,
    gap: gap(b),
    baseGap: gap(a),
    base: brier(a),
    brier: brier(b),
    shadow: avg(b, (r) => (r.shadow - r.y) ** 2),
  };
}
function demo(shift: number) {
  const rng = random(381);
  return [0, shift].map((d) =>
    Array.from({ length: 1500 }, () => {
      const risk = Math.min(1, rng() ** 3 + d / 150);
      const shadow = Math.max(0, risk - 0.08);
      return { risk, shadow, y: Number(rng() < risk - d / 300) };
    }),
  );
}
export default function Drift() {
  const t = useT(),
    [shift, set] = useState(10),
    [custom, load] = useState<R[][] | null>(null),
    [error, fail] = useState(""),
    [leaks, warn] = useState(0);
  const [a, b] = custom || demo(shift),
    m = measures(a, b);
  return (
    <section className="card">
      <span className="pill5">
        {custom
          ? t("Local data", "بيانات محلية")
          : t("Simulated batches", "دفعات محاكاة")}
      </span>
      <h2>
        {t(
          "Score drift and shadow evaluation",
          "انحراف المخاطر وتقييم النموذج البديل",
        )}
      </h2>
      <p>
        {t(
          "Compare two labeled batches. Only load de-identified CSV files. Use cohort A for the reference and B for the new batch.",
          "قارن دفعتين ببيانات مجهولة الهوية. المجموعة A مرجع و B للمقارنة.",
        )}
      </p>
      <div className="flex5">
        <button
          onClick={() =>
            download(
              "drift.csv",
              [
                "cohort,risk,shadow,outcome",
                ...demo(shift).flatMap((s, i) =>
                  s.map((r) =>
                    [i ? "B" : "A", r.risk, r.shadow, r.y].join(","),
                  ),
                ),
              ].join("\n"),
            )
          }
        >
          {t("Example CSV", "ملف تجريبي")}
        </button>
        <input
          type="file"
          aria-label="Drift CSV"
          accept=".csv"
          onChange={async (e) => {
            const f = e.target.files?.[0];
            if (!f) return;
            try {
              if (f.size > 4e6) throw Error();
              const table = Papa.parse<string[]>(await f.text(), {
                skipEmptyLines: "greedy",
              });
              const [h, ...rows] = table.data;
              if (
                table.errors.length ||
                h.slice(0, 4).join() !== "cohort,risk,shadow,outcome" ||
                h.length > 100 ||
                rows.length > 50000
              )
                throw Error();
              const s: R[][] = [[], []];
              for (const row of rows) {
                const [k, x, z, y] = row;
                if (
                  row.length !== h.length ||
                  !["A", "B"].includes(k) ||
                  ![x, z].every((n) => n.trim() && +n >= 0 && +n <= 1) ||
                  !["0", "1"].includes(y)
                )
                  throw Error();
                s[Number(k === "B")].push({ risk: +x, shadow: +z, y: +y });
              }
              if (s.some((g) => g.length < 20)) throw Error();
              warn(
                h.filter(
                  (_, i) =>
                    i !== 3 &&
                    i > 0 &&
                    [0, 1].some((k) =>
                      rows.every(
                        (r) =>
                          r[i].trim() !== "" &&
                          Math.abs(+r[i] - k) === +r[3] &&
                          [0, 1].includes(+r[i]),
                      ),
                    ),
                ).length,
              );
              load(s);
              fail("");
            } catch {
              fail(
                t(
                  "Invalid CSV. Use the example format, at least 20 rows per cohort, scores in [0,1] and binary labels. Maximum 4 MB.",
                  "ملف غير صالح. اتبع المثال وأضف ٢٠ صفاً على الأقل لكل مجموعة.",
                ),
              );
              load(null);
              warn(0);
            }
          }}
        />
        {custom ? (
          <button
            onClick={() => {
              load(null);
              warn(0);
            }}
          >
            {t("Clear", "مسح")}
          </button>
        ) : (
          <Slider label={t("Shift", "التغير")} v={shift} max={60} set={set} />
        )}
      </div>
      {error && <p role="alert">{error}</p>}
      <Stats
        values={[
          ["PSI", m.psi.toFixed(4)],
          ["JS · bits", m.js.toFixed(4)],
          ["W₁ ≈", m.w.toFixed(4)],
          ["A → B", a.length + " → " + b.length],
        ]}
      />
      {m.p.map((x, i) => (
        <div className="bar5" key={i}>
          <span>
            {i * 10}–{i * 10 + 10}%
          </span>
          <div>
            <i style={{ display: "block" }}>
              <i style={{ width: pct(x) }} />
            </i>
            <i style={{ display: "block" }}>
              <i style={{ width: pct(m.q[i]), background: "#f09143" }} />
            </i>
          </div>
          <b>{pct(m.q[i])}</b>
        </div>
      ))}
      <small>
        {t(
          "Teal shows reference share. Orange shows incoming share. Ten bins, smoothed with 0.5 counts.",
          "اللون البرتقالي للبيانات الجديدة والأزرق للمرجع. عشر فئات.",
        )}
      </small>
      <Stats
        values={[
          ["Brier A", m.base.toFixed(4)],
          ["Brier B", m.brier.toFixed(4)],
          ["Shadow B", m.shadow.toFixed(4)],
          [
            t("Calibration gap", "فجوة المعايرة"),
            pct(m.baseGap) + " → " + pct(m.gap),
          ],
        ]}
      />
      <p className="panel5">
        {m.psi > 0.2 || m.brier - m.base > 0.02 || m.gap - m.baseGap > 0.04
          ? t(
              "Review flagged. Check inputs and labeled performance before rollout.",
              "يلزم التحقق من المدخلات والنتائج.",
            )
          : t("Within illustrative thresholds.", "ضمن الحدود الافتراضية.")}{" "}
        {leaks > 0 &&
          t(
            "Possible leakage. Exact label copies or inverses detected.",
            "تسرب محتمل في البيانات.",
          )}
      </p>
      <small>
        {t(
          "PSI above 0.20, Brier increase above 0.02 or calibration gap increase above 0.04 triggers review. A change in outcomes alone cannot establish concept drift.",
          "الحدود إرشادية. تغير النتائج وحده لا يثبت انحراف المفهوم.",
        )}
      </small>
      <div className="flex5">
        <button
          onClick={() =>
            download(
              "audit.json",
              new Blob([
                JSON.stringify({
                  ...m,
                  leaks,
                  reference: a.length,
                  incoming: b.length,
                  simulated: !custom,
                }),
              ]),
            )
          }
        >
          {t("Export model card", "تصدير بطاقة النموذج")}
        </button>
        <a href="#pipeline">{t("Release history", "سجل الإصدارات")}</a>
      </div>
    </section>
  );
}
