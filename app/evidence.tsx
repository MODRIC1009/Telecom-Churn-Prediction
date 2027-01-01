"use client";
import { useState } from "react";
import { useT, num, pct, compact, panel, download } from "./common";
import forecasts from "../lib/horizon.json";
import audit from "../lib/reliability.json";
import trial from "../lib/uplift.json";
import { codes, Code, markets } from "../lib/catalog";
import { score } from "../lib/score";
import Papa from "papaparse";
const methods = Object.keys(
  forecasts.models,
) as (keyof typeof forecasts.models)[];
export function ForecastRange({ code }: { code: Code }) {
  const t = useT(),
    [area, choose] = useState<Code | "GCC">(code),
    [method, select] =
      useState<keyof typeof forecasts.models>("Median ensemble"),
    [shock, stress] = useState(0),
    [step, horizon] = useState(0);
  const series = forecasts.models[method][area],
    past = Array.from({ length: 6 }, (_, i) =>
      (area === "GCC" ? codes : [area]).reduce(
        (s, c) => s + Number(panel[c][2020 + i][0]),
        0,
      ),
    ),
    all = [...past, ...series.map((r) => r.value)],
    max = Math.max(...past, ...series.map((r) => r.upper)) * 1.1;
  const pt = (a: number, i: number) =>
    [25 + i * 59, 210 - (185 * a) / max].join(",");
  return (
    <section>
      <small className="tag3">
        {t("Forecast · annual subscriptions", "توقع الاشتراكات السنوية")}
      </small>
      <h2>{t("How wide is the range?", "نطاق التوقع")}</h2>
      <div className="toolbar">
        <select
          aria-label="Forecast geography"
          value={area}
          onChange={(e) => choose(e.target.value as Code | "GCC")}
        >
          <option>GCC</option>
          {codes.map((c) => (
            <option key={c} value={c}>
              {t(markets[c][0], markets[c][1])}
            </option>
          ))}
        </select>
        <select
          aria-label="Forecast model"
          value={method}
          onChange={(e) => select(e.target.value as typeof method)}
        >
          {methods.map((m) => (
            <option key={m}>{m}</option>
          ))}
        </select>
        <select
          aria-label="Forecast target"
          value={step}
          onChange={(e) => horizon(+e.target.value)}
        >
          {series.map((_, i) => (
            <option key={i} value={i}>
              {2026 + i}
            </option>
          ))}
        </select>
      </div>
      <div className="grid">
        {[
          [t("Point forecast", "التوقع"), compact(series[step].value)],
          [
            t("Historical error range", "نطاق الخطأ التاريخي"),
            compact(series[step].lower) + " – " + compact(series[step].upper),
          ],
          [
            t("Scenario", "سيناريو"),
            compact(series[step].value * (1 + shock / 100)),
          ],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <h3 dir="ltr">{v}</h3>
          </div>
        ))}
      </div>
      <svg
        viewBox="0 0 648 245"
        className="visual"
        direction="ltr"
        role="img"
        aria-label={t(
          "Observed 2020 to 2025 and projected subscriptions through 2030",
          "الاشتراكات والتوقعات حتى ٢٠٣٠",
        )}
      >
        <polygon
          fill="#1db4ae38"
          points={[
            pt(past[5], 5),
            ...series.map((r, i) => pt(r.upper, i + 6)),
            ...series.map((r, i) => pt(r.lower, i + 6)).reverse(),
          ].join(" ")}
        />
        <polyline
          points={past.map(pt).join(" ")}
          stroke="#4783ed"
          strokeWidth="3"
          fill="none"
        />
        <polyline
          points={all
            .slice(5)
            .map((v, i) => pt(v, i + 5))
            .join(" ")}
          fill="none"
          stroke="#13a196"
          strokeDasharray="5 3"
          strokeWidth="3"
        />
        {all.map((v, i) => (
          <g key={i}>
            <circle
              cx={25 + i * 59}
              cy={210 - (185 * v) / max}
              r={i === step + 6 ? 7 : 3.5}
              fill={i < 6 ? "#4783ed" : "#13a196"}
            >
              <title>
                {2020 + i} · {num(v)}
              </title>
            </circle>
            <text
              x={25 + i * 59}
              y={231}
              fontSize={12}
              textAnchor="middle"
              fill="currentColor"
            >
              {2020 + i}
            </text>
          </g>
        ))}
      </svg>
      <label>
        {t("Stress adjustment", "تعديل السيناريو")} · {shock}%
        <input
          type="range"
          min="-30"
          max="30"
          value={shock}
          onChange={(e) => stress(+e.target.value)}
        />
      </label>
      <p>
        {t(
          "The shaded band uses the historical 80% absolute-error order statistic at each horizon. Short, overlapping tests cannot guarantee coverage. GCC points sum the six markets. The stress adjustment changes only the scenario.",
          "يعكس التظليل أخطاء الاختبارات التاريخية عند مستوى ٨٠٪ دون ضمان للتغطية. مجموع الأسواق الستة يحدد توقع الخليج. التعديل للسيناريو فقط.",
        )}
      </p>
      <div className="scroll3">
        <table>
          <thead>
            <tr>
              {[
                t("Method", "المنهج"),
                "MAE",
                "n",
                "2026",
                "2027",
                "2028",
                "2029",
                "2030",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {methods
              .slice()
              .sort(
                (a, b) =>
                  forecasts.models[a][area][step].mae -
                  forecasts.models[b][area][step].mae,
              )
              .map((m) => {
                const a = forecasts.models[m][area];
                return (
                  <tr key={m}>
                    <td>
                      <button onClick={() => select(m)}>{m}</button>
                    </td>
                    <td>{compact(a[step].mae)}</td>
                    <td>{a[step].count}</td>
                    {a.map((q, i) => (
                      <td key={i}>{compact(q.value)}</td>
                    ))}
                  </tr>
                );
              })}
          </tbody>
        </table>
      </div>
      <p>
        {t(
          "Fits with convergence warnings use the previous observation. Warning counts",
          "عند تعذر التقارب تُستخدم القيمة السابقة. عدد التحذيرات",
        )}{" "}
        · {forecasts.warnings.map((a) => a.join(" ")).join(" / ")}
      </p>
      <button
        onClick={() =>
          download(
            "outlook.csv",
            Papa.unparse(
              methods.flatMap((m) =>
                forecasts.models[m][area].map((r, j) => ({
                  area,
                  model: m,
                  year: 2026 + j,
                  ...r,
                  shock,
                  scenario: r.value * (1 + shock / 100),
                })),
              ),
            ),
          )
        }
      >
        {t("Export projections", "تنزيل التوقعات")}
      </button>
    </section>
  );
}
export function Impact() {
  const t = useT(),
    [which, set] = useState(0),
    [fraction, at] = useState(5),
    r = trial.outcomes[which],
    values = [...r.curves.forest, ...r.curves.response],
    max = Math.max(...values),
    min = Math.min(...values),
    y = (v: number) => 175 - (150 * (v - min)) / (max - min);
  return (
    <section>
      <small className="tag3">
        {t("Randomized experiment · retail", "تجربة عشوائية · تجزئة")}
      </small>
      <h2>{t("Who responded to the email?", "من استجاب للرسالة؟")}</h2>
      <p>
        {t(
          "Hillstrom retail trial. Men's email versus no email, 42,613 records. Training and tree construction are separate from the 17,046 evaluation records. Outcomes are site visits and orders, not telecom churn.",
          "تجربة هيلستروم للتجزئة تقارن رسالة الرجال بمجموعة لم تستلم رسالة. الاختبار على ١٧٠٤٦ سجلاً منفصلاً لقياس الزيارة والشراء.",
        )}
      </p>
      <div className="toolbar">
        {[t("Visit", "زيارة"), t("Conversion", "شراء")].map((s, i) => (
          <button key={i} aria-pressed={i === which} onClick={() => set(i)}>
            {s}
          </button>
        ))}
      </div>
      <div className="grid">
        {[
          [t("Control", "ضابطة"), pct(r.control)],
          [t("Treated", "معالجة"), pct(r.treated)],
          [
            t("Difference · 95% CI", "الفرق · فاصل ٩٥٪"),
            (r.ate * 100).toFixed(2) +
              " pp [" +
              (r.lo * 100).toFixed(2) +
              ", " +
              (r.hi * 100).toFixed(2) +
              "]",
          ],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <h3 dir="ltr">{v}</h3>
          </div>
        ))}
      </div>
      <svg className="visual" viewBox="0 0 630 205" direction="ltr">
        <line
          x1="15"
          y1={y(0)}
          x2="615"
          y2={y(r.curves.forest[20])}
          stroke="#8293a2"
          strokeDasharray="6 5"
        />
        {[r.curves.forest, r.curves.response].map((v, j) => (
          <polyline
            key={j}
            points={v.map((a, i) => [15 + 30 * i, y(a)].join(",")).join(" ")}
            fill="none"
            strokeWidth="3"
            stroke={j ? "#e49027" : "#327de2"}
          />
        ))}
        <line
          x1={15 + fraction * 30}
          x2={15 + fraction * 30}
          y1="10"
          y2="183"
          stroke="currentColor"
        />
        <text x="15" y="200" fill="currentColor">
          0%
        </text>
        <text x="580" y="200" fill="currentColor">
          100%
        </text>
      </svg>
      <label>
        {t("Targeted share", "نسبة الاستهداف")} · {fraction * 5}%
        <input
          type="range"
          min="0"
          max="20"
          value={fraction}
          onChange={(e) => at(+e.target.value)}
        />
      </label>
      {(["forest", "response"] as const).map((k) => (
        <div className="stack3" key={k}>
          <strong>
            {k === "forest"
              ? t("Blue · honest causal forest", "أزرق · غابة سببية")
              : t("Amber · response model", "برتقالي · نموذج استجابة")}
          </strong>
          <small>
            AUUC {r.area[k].auuc.toFixed(5)} · Qini {r.area[k].qini.toFixed(5)}
          </small>
          <b>{num(1000 * r.curves[k][fraction])} / 1,000</b>
        </div>
      ))}
      <p>
        {t(
          "Cumulative additional events per 1,000 eligible shoppers, weighted by random assignment. The dashed line represents random targeting. Ranking differences are descriptive.",
          "أحداث إضافية تراكمية لكل ألف شخص مؤهل. الخط المتقطع للاستهداف العشوائي والفروق وصفية.",
        )}
      </p>
      <a href={trial.source}>Hillstrom · scikit-uplift ↗</a>
    </section>
  );
}
export function Confidence({ result }: { result: ReturnType<typeof score> }) {
  const t = useT(),
    x = [1, ...result.values],
    sd = Math.sqrt(
      Math.max(
        0,
        audit.cov.reduce(
          (s, row, i) => s + x[i] * row.reduce((a, v, j) => a + x[j] * v, 0),
          0,
        ),
      ),
    );
  const bound = (n: number) => pct(1 / (1 + Math.exp(-result.logit - n * sd)));
  return (
    <div className="confidence4">
      <b>
        {result.distance > audit.limit
          ? t(
              "Manual review · unusual profile",
              "مراجعة مطلوبة · ملف غير اعتيادي",
            )
          : t("Within reference distance", "ضمن المسافة المرجعية")}
      </b>
      <p>
        {t("Approximate 95% model fit range", "نطاق تقريبي للنموذج ٩٥٪")} ·{" "}
        {bound(-1.96)} – {bound(1.96)}
      </p>
      <small>
        {t(
          "80 bootstrap refits. Distance above the training 99th percentile flags a profile. This range excludes future population changes.",
          "٨٠ إعادة تدريب. تُميز الملفات التي تتجاوز المئين ٩٩ للمسافة. النطاق لا يشمل التغير السكاني.",
        )}
      </small>
    </div>
  );
}
export function Reliability() {
  const t = useT();
  return (
    <>
      <section>
        <small className="tag3">
          {t(
            "Reliability audit · fixed sample split",
            "اختبار الموثوقية · تقسيم ثابت",
          )}
        </small>
        <h2>{t("Champion and challengers", "النموذج الحالي والمنافسون")}</h2>
        <p>
          {t("Lowest validation Brier score", "أقل خطأ تحقق")} ·{" "}
          <b>{audit.selected}</b>.{" "}
          {t(
            "The logistic model remains deployed. The comparison uses 4,225 training, 1,409 validation and 1,409 test rows. Times are CPU measurements on the training machine for a full test batch.",
            "يبقى النموذج اللوجستي مستخدماً. التدريب على ٤٢٢٥ والتحقق والاختبار على ١٤٠٩ لكل منهما. الزمن على جهاز التدريب لدفعة الاختبار.",
          )}
        </p>
        <div className="scroll3">
          <table>
            <thead>
              <tr>
                {[
                  t("Model", "النموذج"),
                  t("Validation Brier", "براير التحقق"),
                  t("Test Brier", "براير الاختبار"),
                  "ROC AUC",
                  "AP",
                  t("Log loss", "الخسارة اللوغاريتمية"),
                  t("Train ms", "التدريب ملي ثانية"),
                  t("Predict ms", "التنبؤ ملي ثانية"),
                  "KiB",
                ].map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {audit.models.map((m) => (
                <tr key={m.name}>
                  <td>{m.name}</td>
                  {[
                    m.validation,
                    m.brier,
                    m.auc,
                    m.ap,
                    m.loss,
                    m.ms,
                    m.inference,
                    m.kb,
                  ].map((v, i) => (
                    <td key={i}>{v.toFixed(4)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          {t(
            "Adversarial validation AUC",
            "اختبار تمييز مجموعتي التدريب والاختبار",
          )}{" "}
          {audit.adversarial.toFixed(3)} · {audit.rejected}/1409{" "}
          {t("flagged for review", "للمراجعة")}
        </p>
        <h3>{t("Learning curve · logistic", "منحنى التعلم")}</h3>
        {audit.learning.map((r) => (
          <div className="stack3" key={r.n}>
            {num(r.n)}
            <div className="track3" style={{ flex: 1 }}>
              <div style={{ width: pct(r.validation) }} />
            </div>
            <b>
              Fit {r.train.toFixed(3)} · Val {r.validation.toFixed(3)}
            </b>
          </div>
        ))}
        <h3>
          {t("Additive boosting · pair effects", "تفاعلات النموذج الجمعي")}
        </h3>
        {audit.interactions.map((r) => (
          <div key={r.pair.join()} className="stack3">
            {r.pair.join(" × ")}
            <b>{r.importance.toFixed(4)}</b>
          </div>
        ))}
        <small>
          {t(
            "Model term importance, descriptive only. Adversarial AUC near 0.5 suggests little detectable split shift.",
            "أهمية وصفية فقط. الاقتراب من ٠٫٥ يشير إلى ضعف القدرة على تمييز التقسيمين.",
          )}
        </small>
      </section>
    </>
  );
}
export function Embedding() {
  const t = useT(),
    [layout, set] = useState<"umap" | "pca">("umap"),
    groups = audit.projection.groups,
    axis = (i: number) => groups.map((g) => g[layout][i]),
    coord = (n: number, i: number) =>
      0.1 +
      (0.8 * (n - Math.min(...axis(i)))) /
        Math.max(0.00001, Math.max(...axis(i)) - Math.min(...axis(i)));
  return (
    <section>
      <h3>{t("Density clusters · HDBSCAN", "تجمعات الكثافة")}</h3>
      <div className="toolbar">
        {(["umap", "pca"] as const).map((k) => (
          <button key={k} aria-pressed={layout === k} onClick={() => set(k)}>
            {k.toUpperCase()}
          </button>
        ))}
      </div>
      <svg className="visual" viewBox="0 0 600 290">
        <rect width={600} height={290} fill="#061c34" rx={15} />
        {groups.map((g) => (
          <g
            key={g.id}
            transform={
              "translate(" +
              coord(g[layout][0], 0) * 600 +
              " " +
              coord(g[layout][1], 1) * 290 +
              ")"
            }
          >
            <circle
              fill={g.id < 0 ? "#8495ac" : "#41d4ca"}
              fillOpacity={0.72}
              stroke="#dbffff"
              r={6 + Math.sqrt(g.n) * 0.35}
            >
              <title>
                {g.n} · {pct(g.rate)}
              </title>
            </circle>
            <text fill="white" textAnchor="middle" fontSize="12" y={4}>
              {g.id < 0 ? "N" : g.id + 1}
            </text>
          </g>
        ))}
      </svg>
      <p>
        {t(
          "Centroids only. N denotes noise.",
          "مراكز المجموعات فقط. N للضوضاء.",
        )}{" "}
        · {num(audit.projection.noise)} · UMAP trustworthiness{" "}
        {audit.projection.trust.toFixed(3)} · K-means ARI{" "}
        {num(audit.stability.reduce((a, b) => a + b) / audit.stability.length)}
      </p>
      <details>
        <summary>{t("Inspect groups", "استعرض المجموعات")}</summary>
        {groups.map((g) => (
          <div className="stack3" key={g.id}>
            #{g.id < 0 ? "N" : g.id + 1}
            <span>{num(g.n)}</span>
            <b>{pct(g.rate)}</b>
          </div>
        ))}
      </details>
    </section>
  );
}
