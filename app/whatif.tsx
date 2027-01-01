import { useState } from "react";
import { score, Row } from "../lib/score";
import { useT, pct } from "./common";
import model from "../lib/model.json";
import audit from "../lib/reliability.json";
export function WhatIf({ row, labels }: { row: Row; labels: string[] }) {
  const t = useT(),
    [minimum, target] = useState(35),
    [key, field] = useState("MonthlyCharges");
  const base = score(row),
    support =
      row.InternetService === "No" ? ["No internet service"] : ["No", "Yes"],
    offers = [];
  for (const contract of model.schema.levels.Contract)
    for (const help of support)
      for (const security of support) {
        const candidate = {
          ...row,
          Contract: contract,
          TechSupport: help,
          OnlineSecurity: security,
        };
        const changed = Object.keys(candidate).filter(
          (k) => candidate[k as keyof typeof candidate] !== row[k],
        );
        const result = score(candidate);
        if (changed.length && result.distance <= audit.limit)
          offers.push({ candidate, changed, risk: result.risk });
      }
  const winner = offers
    .filter((o) => o.risk <= minimum / 100)
    .sort((a, b) => a.changed.length - b.changed.length || a.risk - b.risk)[0];
  const names = [
    ...Object.keys(model.schema.stats),
    ...Object.keys(model.schema.levels),
  ];
  const terms = Object.entries(base.terms).sort(
    (a, b) => Math.abs(b[1]) - Math.abs(a[1]),
  );
  const cumulative = [base.base];
  for (const [, v] of terms) cumulative.push(cumulative.at(-1)! + v);
  const lower = Math.min(0, ...cumulative),
    upper = Math.max(0, ...cumulative),
    position = (v: number) => 180 + (350 * (v - lower)) / (upper - lower);
  const limit = key === "MonthlyCharges" ? 120 : key === "tenure" ? 72 : 9000;
  const curve = Array.from({ length: 25 }, (_, i) => {
    const input = (i * limit) / 24;
    const r = score({ ...row, [key]: String(input) });
    return { input, p: r.risk, flag: r.distance > audit.limit };
  });
  return (
    <section>
      <h3>{t("Explore alternative profiles", "استكشف ملفات بديلة")}</h3>
      <p>
        {t(
          "Search contract, support and security combinations with other fields fixed. Choose the smallest number of edits below a target. Flagged profiles are excluded. These are sensitivity checks, not offer recommendations.",
          "مقارنة العقود والدعم والأمان مع ثبات البقية. أقل تغييرات لبلوغ الهدف بعد استبعاد الملفات غير المعتادة. ليست توصيات عروض.",
        )}
      </p>
      <label>
        {t("Target score", "الدرجة المستهدفة")} · {minimum}%{" "}
        <input
          aria-label="Target risk"
          type="range"
          value={minimum}
          min={1}
          max={95}
          onChange={(e) => target(+e.target.value)}
        />
      </label>
      <p>
        {base.risk <= minimum / 100
          ? t(
              "The current profile meets the target.",
              "الملف الحالي يحقق الهدف.",
            )
          : winner
            ? winner.changed
                .map(
                  (k) =>
                    labels[names.indexOf(k)] +
                    " → " +
                    winner.candidate[k as keyof typeof winner.candidate],
                )
                .join(" · ") +
              " · " +
              pct(winner.risk)
            : t(
                "No eligible combination reaches the target.",
                "لا توجد تركيبة مناسبة.",
              )}
      </p>
      <div className="grid two">
        <div>
          <h3>{t("Log-odds waterfall", "تسلسل لوغاريتم الأرجحية")}</h3>
          <svg viewBox="0 0 610 320" className="visual" direction="ltr">
            <line
              x1={position(0)}
              x2={position(0)}
              y1="15"
              y2="302"
              stroke="#8899ae"
              strokeDasharray="4 3"
            />
            {terms.map(([k, v], i) => (
              <g key={k} transform={"translate(0," + (i * 28 + 20) + ")"}>
                <text x={4} y={15} fill="currentColor" fontSize="13">
                  {labels[names.indexOf(k)]}
                </text>
                <rect
                  rx={3}
                  x={position(Math.min(cumulative[i], cumulative[i + 1]))}
                  width={Math.max(
                    0.8,
                    Math.abs(
                      position(cumulative[i]) - position(cumulative[i + 1]),
                    ),
                  )}
                  height={19}
                  fill={v >= 0 ? "#3679ed" : "#0aaa8a"}
                />
                <text x={549} y={15} fontSize={13} fill="currentColor">
                  {v.toFixed(2)}
                </text>
              </g>
            ))}
          </svg>
          <small>
            {base.base.toFixed(2)} → {base.logit.toFixed(2)}
          </small>
        </div>
        <div>
          <h3>
            {t("Individual conditional expectation", "التوقع الشرطي الفردي")}
          </h3>
          <select
            aria-label="Sensitivity field"
            value={key}
            onChange={(e) => field(e.target.value)}
          >
            {Object.keys(model.schema.stats).map((k, i) => (
              <option key={k} value={k}>
                {labels[i]}
              </option>
            ))}
          </select>
          <svg viewBox="0 0 465 250" className="visual" direction="ltr">
            <polyline
              fill="none"
              stroke="#4182ee"
              strokeWidth="3"
              points={curve
                .map((v, i) => [16 + i * 17, 200 - v.p * 176].join(","))
                .join(" ")}
            />
            {curve.map((v, i) => (
              <circle
                key={i}
                cx={16 + i * 17}
                cy={200 - v.p * 176}
                fill={v.flag ? "#e98730" : "#1aafa0"}
                r={4}
              >
                <title>
                  {v.input} · {pct(v.p)}
                </title>
              </circle>
            ))}
            <text fill="currentColor" x="16" y="226">
              0
            </text>
            <text fill="currentColor" x="405" y="226">
              {limit}
            </text>
          </svg>
          <small>
            {t(
              "All other inputs held fixed. Orange indicates unusual combinations. Check billing consistency separately.",
              "ثبات المدخلات الأخرى. البرتقالي للتركيبات غير المعتادة. تحقق من توافق الفاتورة.",
            )}
          </small>
        </div>
      </div>
    </section>
  );
}
