"use client";
import { useState, useMemo } from "react";
import diagnostics from "../lib/explain.json";
import { useT, pct, num, download } from "./common";
import Papa from "papaparse";
export function Inspector() {
  const t = useT(),
    [field, choose] = useState("tenure"),
    allowed = diagnostics.rows.filter(
      (r) =>
        !["InternetService", "OnlineSecurity", "TechSupport"].includes(r.field),
    ),
    curve = allowed.find((r) => r.field === field)!.curve;
  return (
    <>
      <section>
        <small className="tag3">
          {t(
            "Deployed logistic model · 1,409 test records",
            "النموذج اللوجستي · ١٤٠٩ سجلات اختبار",
          )}
        </small>
        <h2>{t("What drives the sample score?", "ما المؤثرات على الدرجة؟")}</h2>
        <p>
          {t(
            "Mean absolute interventional SHAP in log odds. Each original field groups its encoded columns. Attribution is relative to the training mean.",
            "متوسط القيمة المطلقة لأثر كل حقل على لوغاريتم الأرجحية مقارنة بمتوسط التدريب.",
          )}
        </p>
        {diagnostics.rows
          .slice()
          .sort((a, b) => b.shap - a.shap)
          .map((o) => (
            <div key={o.field} className="stack3">
              <span>{o.field}</span>
              <div className="track3" style={{ flex: 1 }}>
                <div
                  style={{
                    width: pct(
                      o.shap / Math.max(...diagnostics.rows.map((r) => r.shap)),
                    ),
                  }}
                />
              </div>
              <b>{o.shap.toFixed(3)}</b>
            </div>
          ))}
      </section>
      <div className="grid two">
        <section>
          <h3>{t("Permutation importance", "أهمية المتغيرات")}</h3>
          <p>
            {t(
              "AUC loss ± standard deviation over 30 shuffles. Service fields move together to preserve valid combinations.",
              "انخفاض المساحة تحت المنحنى في ٣٠ تبديلًا مع تبديل الخدمات المرتبطة معاً.",
            )}
          </p>
          {diagnostics.permutations
            .slice()
            .sort((a, b) => b.drop - a.drop)
            .map((r) => (
              <div key={r.field} className="stack3">
                {r.field}
                <b dir="ltr">
                  {r.drop.toFixed(3)} ± {r.sd.toFixed(3)}
                </b>
              </div>
            ))}
        </section>
        <section>
          <h3>{t("Partial dependence", "الاعتماد الجزئي")}</h3>
          <p>
            {t(
              "Average score when one field is set across the test sample. Correlated fields may create unrealistic combinations. Avoid causal interpretations.",
              "متوسط الدرجة عند تثبيت حقل واحد. بعض التراكيب قد تكون غير واقعية. لا تثبت السببية.",
            )}
          </p>
          <select
            aria-label="Dependence field"
            value={field}
            onChange={(e) => choose(e.target.value)}
          >
            {allowed.map((o) => (
              <option key={o.field}>{o.field}</option>
            ))}
          </select>
          {curve.map((a, i) => (
            <div key={i} className="stack3">
              {a.level}
              <div className="track3" style={{ flex: 1 }}>
                <div style={{ width: pct(a.risk) }} />
              </div>
              <b>{pct(a.risk)}</b>
            </div>
          ))}
        </section>
      </div>
      <section>
        <h3>
          {t("Subgroup audit · 50% threshold", "مراجعة المجموعات · عتبة ٥٠٪")}
        </h3>
        <p>
          {t(
            "Compare average scores with outcomes. FPR counts alerts among non-churners. FNR counts misses among churners. Small groups can fluctuate widely.",
            "قارن متوسط التنبؤ بالنتيجة. معدلات الإنذارات الخاطئة والإغفال تتقلب في المجموعات الصغيرة.",
          )}
        </p>
        <div className="scroll3">
          <table>
            <thead>
              <tr>
                {[
                  t("Group", "المجموعة"),
                  t("Level", "الفئة"),
                  "n",
                  t("Mean score", "متوسط الدرجة"),
                  t("Observed", "فعلي"),
                  "FPR",
                  "FNR",
                ].map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {diagnostics.audit.map((a) => (
                <tr key={a.field + a.level}>
                  <td>{a.field}</td>
                  <td>{a.level}</td>
                  <td>{num(a.n)}</td>
                  <td>{pct(a.mean)}</td>
                  <td>{pct(a.observed)}</td>
                  <td>{pct(a.fpr)}</td>
                  <td>{pct(a.fnr)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <button
          onClick={() => download("audit.csv", Papa.unparse(diagnostics.audit))}
        >
          {t("Export audit", "تصدير")}
        </button>
      </section>
    </>
  );
}

export function Correlations({ rows }: { rows: string[][] }) {
  const t = useT(),
    data = useMemo(() => {
      const [headers, ...body] = rows,
        fields = headers
          .map((k, i) => ({
            k,
            v: body.map((r) => (r[i].trim() ? Number(r[i]) : NaN)),
          }))
          .filter((o) => o.v.every(Number.isFinite) && new Set(o.v).size > 1)
          .slice(0, 10);
      const z = fields.map(({ v }) => {
        const mean = v.reduce((s, x) => s + x, 0) / v.length,
          sd = Math.sqrt(v.reduce((s, x) => s + (x - mean) ** 2, 0));
        return v.map((x) => (x - mean) / sd);
      });
      return fields.map((o, i) => ({
        k: o.k,
        s: z.map((a) => a.reduce((s, v, j) => s + v * z[i][j], 0)),
      }));
    }, [rows]);
  return (
    <section>
      <h3>{t("Correlation and cleaning", "الارتباط والتنظيف")}</h3>
      <p>
        {t(
          "Pearson correlation for up to ten complete, nonconstant numeric columns. Review possible identifiers before use.",
          "ارتباط بيرسون لعشرة أعمدة رقمية مكتملة ومتغيرة. راجع المعرفات قبل الاستخدام.",
        )}
      </p>
      {data.length >= 2 ? (
        <div className="scroll3">
          <table>
            <thead>
              <tr>
                <th>r</th>
                {data.map((r) => (
                  <th key={r.k}>{r.k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.map((o) => (
                <tr key={o.k}>
                  <td>{o.k}</td>
                  {o.s.map((r, i) => (
                    <td
                      key={i}
                      style={{
                        background:
                          (r < 0 ? "rgba(243,137,82," : "rgba(22,165,187,") +
                          Math.abs(r) * 0.38 +
                          ")",
                      }}
                    >
                      {r.toFixed(2)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p>{t("Two numeric columns required.", "يلزم عمودان رقميان.")}</p>
      )}
      <p>
        {t(
          "Clean export trims whitespace, removes duplicate rows and escapes spreadsheet formulas. All fields remain in the local file.",
          "التصدير يزيل المسافات والتكرار ويحمي من صيغ الجداول. تبقى كل الأعمدة في الملف المحلي.",
        )}
      </p>
      <button
        onClick={() => {
          const [h, ...body] = rows;
          const unique = new Set(
            body.map((a) => JSON.stringify(a.map((v) => v.trim()))),
          );
          download(
            "clean.csv",
            Papa.unparse([h, ...Array.from(unique, (s) => JSON.parse(s))], {
              escapeFormulae: true,
            }),
          );
        }}
      >
        {t("Export clean CSV", "تصدير ملف نظيف")}
      </button>
    </section>
  );
}
