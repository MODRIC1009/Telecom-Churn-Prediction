import { useMemo, useState } from "react";
import { useT, download, num, pct } from "./common";
import { frontier, lifecycle } from "../lib/decisions";
import Papa from "papaparse";
export function Decisions() {
  const t = useT(),
    [budget, B] = useState(80000),
    [cap, C] = useState(6000),
    [shock, S] = useState(3),
    [freq, F] = useState(1),
    [weight, W] = useState(40);
  const rows = useMemo(
    () => frontier(budget, cap, shock, freq),
    [budget, cap, shock, freq],
  );
  const utility = (p: (typeof rows)[number]) =>
    p.profit * (100 - weight) + p.floor * weight;
  const best = rows.reduce((a, b) => (utility(a) >= utility(b) ? a : b));
  const [inputs, set] = useState([160, 18, 140, 4, 1, 4, 2, 4, 18]),
    points = lifecycle(inputs),
    last = points[35];
  return (
    <div className="studio3">
      <section>
        <small className="tag3">
          {t("Simulated · two distinct audiences", "محاكاة · جمهوران منفصلان")}
        </small>
        <h2>{t("Reach versus downside", "الوصول مقابل المخاطر")}</h2>
        <p>
          {t(
            "Offer A reaches up to 5,000 at AED 20, with 8 points of lift and AED 350 margin. Offer B reaches 3,000 at AED 12, 5.5 points and AED 300. In stress, A loses the full shock and B loses half. Follow-ups consume capacity at fixed package cost.",
            "العرض أ حتى ٥٠٠٠ بتكلفة ٢٠ وهامش ٣٥٠ وزيادة ٨ نقاط. ب حتى ٣٠٠٠ بتكلفة ١٢ وهامش ٣٠٠ وزيادة ٥٫٥ نقاط. أثر الصدمة على ب نصف أثرها على أ.",
          )}
        </p>
        <div className="grid two">
          {[
            t("Budget", "الميزانية"),
            t("Contact capacity", "سعة الاتصال"),
            t("Lift shock · pp", "صدمة الأثر"),
            t("Contacts per person", "التواصل للفرد"),
            t("Weight on downside %", "وزن الخطر ٪"),
          ].map((label, i) => (
            <label key={i}>
              {label} · {[budget, cap, shock, freq, weight][i]}
              <input
                type="range"
                min={i === 3 ? 1 : 0}
                step={[1000, 100, 0.5, 1, 1][i]}
                max={[150000, 16000, 10, 4, 100][i]}
                value={[budget, cap, shock, freq, weight][i]}
                onChange={(e) => [B, C, S, F, W][i](+e.target.value)}
              />
            </label>
          ))}
        </div>
        <h3>
          A · {num(best.a)} &nbsp; B · {num(best.b)}
        </h3>
        <p>
          {t("Expected profit", "الربح المتوقع")} AED {num(best.profit)} ·{" "}
          {t("Stress profit", "الربح عند الصدمة")} AED {num(best.floor)} ·{" "}
          {num(best.saves)} {t("saves", "حالة استبقاء")}
        </p>
        <svg
          viewBox="0 0 620 235"
          className="visual"
          role="img"
          aria-label="Pareto frontier"
        >
          <path d="M35 14V204H604" stroke="currentColor" fill="none" />
          <text x={43} y={18} fill="currentColor" fontSize="12">
            AED ↑
          </text>
          <text x={360} y={224} fill="currentColor" fontSize="12">
            {t("Reach → 8,000", "وصول ٨٠٠٠")}
          </text>
          {rows.map((r) => (
            <circle
              key={r.a + "-" + r.b}
              cx={35 + (r.reach / 8000) * 560}
              cy={200 - (r.profit / 54000) * 157}
              r={3}
              fill={r.floor < 0 ? "#ea805a" : "#1f9fbc"}
            >
              <title>
                {r.reach} · AED {num(r.profit)} / {num(r.floor)}
              </title>
            </circle>
          ))}
          <circle
            cx={35 + (best.reach / 8000) * 560}
            cy={200 - (best.profit / 54000) * 157}
            r={8}
            fill="none"
            stroke="currentColor"
            strokeWidth={2}
          />
        </svg>
        <p>
          {t(
            "Pareto frontier in 100-person increments. Orange means a stress loss. The ring maximizes weighted expected and stress profit. Zero contacts is an option.",
            "حدود باريتو بمضاعفات المئة. البرتقالي للخسارة والحلقة لأفضل ربح موزون. يمكن عدم التواصل.",
          )}
        </p>
        <button
          onClick={() =>
            download(
              "pareto.csv",
              Papa.unparse(
                rows.map((r) => ({ ...r, budget, cap, shock, freq, weight })),
              ),
            )
          }
        >
          {t("Export frontier", "تصدير الحدود")}
        </button>
      </section>
      <section>
        <small className="tag3">
          {t("Illustrative subscriber · synthetic", "مشترك افتراضي")}
        </small>
        <h2>{t("Renewal journey", "رحلة التجديد")}</h2>
        <div className="grid">
          {[
            t("Monthly bill AED", "الفاتورة"),
            t("Tenure", "مدة الاشتراك"),
            t("Competitor AED", "سعر المنافس"),
            t("Experience / 5", "التجربة"),
            t("Support issues", "مشاكل الدعم"),
            t("Discount %", "الخصم"),
            t("Loyalty AED / month", "مكافآت شهرية"),
            t("Renewal incentive AED", "حافز التجديد"),
            t("Usage GB", "الاستخدام"),
          ].map((label, i) => (
            <label key={i}>
              {label} · {inputs[i]}
              <input
                type="range"
                min={i === 3 ? 1 : 0}
                max={[500, 72, 500, 5, 12, 40, 20, 6, 100][i]}
                value={inputs[i]}
                onChange={(e) =>
                  set(inputs.map((v, j) => (j === i ? +e.target.value : v)))
                }
              />
            </label>
          ))}
        </div>
        <h3>
          {t("36-month margin difference", "فرق الهامش خلال ٣٦ شهراً")} · AED{" "}
          {num(last.delta)}
        </h3>
        <svg viewBox="0 0 620 220" className="visual">
          {["baseline", "offer"].map((k, i) => (
            <polyline
              key={k}
              stroke={i ? "#10ae91" : "#4d86e3"}
              strokeWidth="3"
              fill="none"
              points={points
                .map((p) =>
                  [p.month * 16.5, 190 - 170 * (i ? p.offer : p.baseline)].join(
                    " ",
                  ),
                )
                .join(" ")}
            />
          ))}
          {[1, 12, 24, 36].map((n) => (
            <text
              key={n}
              x={16.5 * n}
              y="210"
              fill="currentColor"
              textAnchor="middle"
            >
              {n}
            </text>
          ))}
        </svg>
        <p>
          {t("Blue baseline", "الأساس الأزرق")} {pct(last.baseline)} ·{" "}
          {t("Green offer", "العرض الأخضر")} {pct(last.offer)} ·{" "}
          {t(
            "remaining at month 36. Assumed churn formula, annual renewals, 55% gross margin and 8% discount rate. No fitted customer outcomes.",
            "متبقون عند الشهر ٣٦. معادلة افتراضية وتجديد سنوي وهامش ٥٥٪ وخصم ٨٪.",
          )}
        </p>
        <button onClick={() => download("journey.csv", Papa.unparse(points))}>
          {t("Export monthly path", "تصدير المسار الشهري")}
        </button>
      </section>
    </div>
  );
}
