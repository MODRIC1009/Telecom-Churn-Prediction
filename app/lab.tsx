import { WhatIf } from "./whatif";
import { Decisions } from "./decision";
import { Confidence } from "./evidence";
import { PublicStudy } from "./benchmark";
import { CarrierLab } from "./carrier";
import { Optimize, Monitor, Tuning } from "./tools";
import { useState } from "react";
import Papa from "papaparse";
import model from "../lib/model.json";
import { example, score, campaign, Row } from "../lib/score";
import { Field, Metric, compact, useT, download, num, pct } from "./common";
const arabic: Record<string, string> = {
  "Month-to-month": "شهري",
  "One year": "سنة",
  "Two year": "سنتان",
  "Fiber optic": "ألياف بصرية",
  "No internet service": "بلا إنترنت",
  "Electronic check": "شيك إلكتروني",
  "Mailed check": "شيك بالبريد",
  "Credit card (automatic)": "بطاقة ائتمان تلقائية",
  "Bank transfer (automatic)": "تحويل مصرفي تلقائي",
  "Random forest": "الغابة العشوائية",
  "Logistic regression": "الانحدار اللوجستي",
  "Extra trees": "أشجار عشوائية إضافية",
  "Histogram boosting": "التعزيز بالمدرج التكراري",
  Contract: "العقد",
  SeniorCitizen: "كبار السن",
  InternetService: "الإنترنت",
  No: "لا",
};
function Notice() {
  const t = useT();
  return (
    <p className="notice">
      {t(
        "Telco sample · 7,043 records. This research model has no GCC customer data. Scores describe the sample's churn label without a future time horizon.",
        "عينة بحثية من ٧٠٤٣ سجلاً بلا بيانات عملاء خليجيين. لا تمثل النتائج توقعات لفترة زمنية محددة.",
      )}
    </p>
  );
}
export function Predict() {
  const [r, edit] = useState(example),
    [base, save] = useState(example),
    t = useT();
  const labels = [
    t("Tenure (months)", "مدة الاشتراك"),
    t("Monthly charges", "التكلفة الشهرية"),
    t("Total charges", "إجمالي التكلفة"),
    t("Senior citizen", "كبير السن"),
    t("Dependents", "معالون"),
    t("Contract", "العقد"),
    t("Internet service", "الإنترنت"),
    t("Online security", "الأمن الإلكتروني"),
    t("Tech support", "الدعم الفني"),
    t("Payment method", "طريقة الدفع"),
  ];
  function update(k: string, v: string) {
    const n = { ...r, [k]: v };
    if (k === "InternetService")
      for (const key of ["OnlineSecurity", "TechSupport"]) {
        if (v === "No") n[key] = "No internet service";
        else if (r[k] === "No") n[key] = "No";
      }
    edit(n);
  }
  const result = score(r);
  const diff = result.risk - score(base).risk;
  return (
    <>
      <Notice />
      <div className="grid two">
        <section>
          <div className="row">
            <h3>{t("Customer profile", "ملف العميل")}</h3>
            <button
              className="end"
              onClick={() => {
                edit(example);
                save(example);
              }}
            >
              {t("Reset", "إعادة ضبط")}
            </button>
          </div>
          <p>
            {t(
              "Enter charges in the sample's original units. Change fields to compare scenarios.",
              "أدخل القيم بوحدات العينة الأصلية وقارن السيناريوهات.",
            )}
          </p>
          <div className="grid fields">
            {Object.keys(example).map((k, i) =>
              i < 3 ? (
                <Field
                  key={k}
                  title={labels[i]}
                  min={0}
                  max={[72, 120, 9000][i]}
                  value={Number(r[k])}
                  set={(n) => update(k, String(n))}
                  step={i === 0 ? 1 : 0.01}
                />
              ) : (
                <label key={k}>
                  {labels[i]}
                  <select
                    value={r[k]}
                    onChange={(e) => update(k, e.target.value)}
                  >
                    {model.schema.levels[k as keyof typeof model.schema.levels]
                      .filter(
                        (v) =>
                          !["OnlineSecurity", "TechSupport"].includes(k) ||
                          (r.InternetService === "No") ===
                            (v === "No internet service"),
                      )
                      .map((v) => (
                        <option value={v} key={v}>
                          {v === "0" || v === "No"
                            ? t("No", "لا")
                            : v === "1" || v === "Yes"
                              ? t("Yes", "نعم")
                              : t(v, arabic[v] ?? v)}
                        </option>
                      ))}
                  </select>
                </label>
              ),
            )}
          </div>
          <button className="primary" onClick={() => save(r)}>
            {t("Set comparison baseline", "تثبيت خط المقارنة")}
          </button>
        </section>
        <section>
          <small>
            {t("Churn score", "درجة المغادرة")} · {t("Cluster", "مجموعة")}{" "}
            {result.segment}
          </small>
          <h2>{pct(result.risk)}</h2>
          <progress max={1} value={result.risk} />
          <Confidence result={result} />
          <p>
            {(diff * 100).toFixed(1)}{" "}
            {t(
              "percentage points from baseline. Changes show sensitivity, not intervention effects.",
              "نقطة مئوية مقارنة بالأساس. التغييرات لا تثبت السببية.",
            )}
          </p>
          <h3>{t("What moved the score?", "مساهمات العوامل")}</h3>
          <p>
            {t(
              "Log-odds contributions relative to training means. Blue raises risk, green lowers it.",
              "مساهمات لوغاريتم الأرجحية. الأزرق يزيد المخاطر والأخضر يخفضها.",
            )}
          </p>
          {Object.entries(result.terms)
            .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
            .map(([k, v]) => (
              <div key={k} className="factor">
                <span>{labels[Object.keys(example).indexOf(k)]}</span>
                <i
                  style={{
                    width: Math.min(100, Math.abs(v) * 55) + "%",
                    background: v > 0 ? "#2563eb" : "#079d84",
                  }}
                />
                <b dir="ltr">{v.toFixed(2)}</b>
              </div>
            ))}
          <h3>{t("Contract sensitivity", "حساسية العقد")}</h3>
          <p>
            {t(
              "Hold every other input fixed. These are hypothetical scores, not expected retention effects.",
              "درجات افتراضية عند تغيير العقد فقط وليست آثاراً سببية.",
            )}
          </p>
          {model.schema.levels.Contract.map((v) => (
            <div className="factor" key={v}>
              <span>{t(v, arabic[v] ?? v)}</span>
              <i
                style={{
                  width: pct(score({ ...r, Contract: v }).risk),
                  background: "#0e9b87",
                }}
              />
              <b>{pct(score({ ...r, Contract: v }).risk)}</b>
            </div>
          ))}
          <small>
            {t("Baseline log odds", "أساس النموذج")} {result.base.toFixed(3)}
          </small>
        </section>
      </div>
      <WhatIf row={r} labels={labels} />
    </>
  );
}
type Output = { row: number; score: number; cluster: number };
export function Batch() {
  const [carrier, toggle] = useState(false);
  const t = useT();
  return (
    <>
      <div className="toolbar">
        <button aria-pressed={!carrier} onClick={() => toggle(false)}>
          {t("Sample model", "نموذج العينة")}
        </button>
        <button aria-pressed={carrier} onClick={() => toggle(true)}>
          {t("Carrier validation", "تقييم نموذج المشغل")}
        </button>
      </div>
      {carrier ? <CarrierLab /> : <SampleBatch />}
    </>
  );
}
function SampleBatch() {
  const [results, set] = useState<Output[]>([]),
    [error, fail] = useState(""),
    [busy, lock] = useState(false),
    t = useT();
  async function parse(file: File) {
    set([]);
    fail("");
    lock(true);
    try {
      if (file.size > 5000000) throw Error("5 MB maximum");
      const { data, errors, meta } = Papa.parse<Row>(await file.text(), {
        header: true,
        skipEmptyLines: "greedy",
      });
      if (
        errors.length ||
        Object.keys(meta.renamedHeaders ?? {}).length ||
        !data.length ||
        data.length > 10000
      )
        throw Error("Check CSV format and row count");
      for (const k of Object.keys(example))
        if (!meta.fields?.includes(k)) throw Error("Missing " + k);
      set(
        data
          .map((row, i) => {
            try {
              const { risk, segment } = score(row);
              return { row: i + 1, score: +risk.toFixed(6), cluster: segment };
            } catch (e) {
              throw Error("Record " + (i + 1) + " · " + (e as Error).message);
            }
          })
          .sort((a, b) => b.score - a.score),
      );
    } catch (e) {
      fail((e as Error).message);
    } finally {
      lock(false);
    }
  }
  async function excel() {
    const Excel = (await import("exceljs")).default;
    const book = new Excel.Workbook(),
      sheet = book.addWorksheet("Scores");
    sheet.addRow(["Record", "Score", "Cluster"]);
    for (const r of results) sheet.addRow([r.row, r.score, r.cluster]);
    download(
      "scores.xlsx",
      new Blob([(await book.xlsx.writeBuffer()) as ArrayBuffer]),
    );
  }
  return (
    <>
      <Notice />
      <section>
        <h3>{t("Score a CSV on this device", "معالجة الملف على جهازك")}</h3>
        <p>
          {t(
            "Up to 10,000 records and 5 MB. Use the exact sample headers and categories. Files stay in memory. Remove identifiers before importing. Only row numbers, scores and clusters are exported.",
            "حتى ١٠ آلاف سجل و٥ ميغابايت. استخدم تنسيق النموذج واحذف المعرفات. تتم المعالجة محلياً.",
          )}
        </p>
        <div className="toolbar">
          <button
            onClick={() =>
              download(
                "template.csv",
                Papa.unparse([
                  example,
                  {
                    ...example,
                    tenure: "34",
                    Contract: "One year",
                    TotalCharges: "2992",
                  },
                ]),
              )
            }
          >
            {t("Sample CSV", "ملف تجريبي")}
          </button>
          <input
            disabled={busy}
            type="file"
            accept=".csv"
            aria-label="CSV"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) parse(f);
              e.target.value = "";
            }}
          />
        </div>
        {error && (
          <p role="alert" className="negative">
            {error}
          </p>
        )}
        {results.length > 0 && (
          <>
            <h3>
              {results.length} {t("records · mean score", "سجلات · المتوسط")}{" "}
              {pct(results.reduce((a, b) => a + b.score, 0) / results.length)}
            </h3>
            <div className="toolbar">
              <button
                onClick={() => download("scores.csv", Papa.unparse(results))}
              >
                CSV ↓
              </button>
              <button onClick={excel}>Excel ↓</button>
              <button
                onClick={() =>
                  download(
                    "scores.json",
                    new Blob([JSON.stringify(results)], {
                      type: "application/json",
                    }),
                  )
                }
              >
                JSON ↓
              </button>
              <button onClick={() => set([])}>{t("Clear", "مسح")}</button>
            </div>
            <Monitor values={results.map((v) => v.score)} />
            <p>{t("Highest scores · first 50", "أعلى ٥٠ درجة")}</p>
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>{t("Score", "الدرجة")}</th>
                  <th>{t("Cluster", "المجموعة")}</th>
                </tr>
              </thead>
              <tbody>
                {results.slice(0, 50).map((r) => (
                  <tr key={r.row}>
                    <td>{r.row}</td>
                    <td>{pct(r.score)}</td>
                    <td>{r.cluster}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </section>
    </>
  );
}
export function Retention() {
  const [n, N] = useState(8000),
    [budget, B] = useState(100000),
    [cost, C] = useState(20),
    [effect, E] = useState(8),
    [margin, M] = useState(350),
    t = useT();
  const v = campaign(n, budget, cost, effect, margin);
  return (
    <>
      <p className="notice">
        {t(
          "Scenario only · Assume a single offer, fixed cost per contact and equal contribution per additional customer retained over the campaign horizon. Estimate incremental retention with a controlled trial.",
          "محاكاة لعرض واحد بتكلفة ثابتة ومساهمة متساوية لكل عميل إضافي. يتطلب قياس الأثر تجربة منضبطة.",
        )}
      </p>
      <div className="grid three">
        <Metric
          title={t("Additional customers retained", "العملاء الإضافيون")}
          value={num(v.saved)}
          note={num(v.contacts) + " " + t("contacts", "اتصالات")}
        />
        <Metric
          title={t("Incremental profit", "الربح الإضافي")}
          value={"AED " + num(v.profit)}
          note={t("Spend", "التكلفة") + " · " + num(v.spend)}
        />
        <Metric
          title={t("Campaign ROI", "عائد الحملة")}
          value={v.roi === null ? "—" : pct(v.roi)}
          note={t("Break-even lift", "حد التعادل") + " · " + pct(v.breakEven)}
        />
      </div>
      <div className="grid two">
        <section>
          <h3>{t("Campaign assumptions", "افتراضات الحملة")}</h3>
          <div className="grid fields">
            <Field
              title={t("Eligible customers", "العملاء")}
              value={n}
              set={N}
            />
            <Field
              title={t("Budget · AED", "الميزانية")}
              value={budget}
              set={B}
              max={1e8}
            />
            <Field
              title={t("Cost per contact · AED", "التكلفة لكل عميل")}
              value={cost}
              set={C}
              min={1}
            />
            <Field
              title={t("Margin per save · AED", "الهامش لكل عميل")}
              value={margin}
              set={M}
              min={1}
            />
          </div>
          <label>
            {t("Incremental retention", "الاحتفاظ الإضافي")} · {effect} pp
            <input
              type="range"
              min={0}
              max={30}
              step={0.5}
              value={effect}
              onChange={(e) => E(+e.target.value)}
            />
          </label>
          <p>
            {t("Unused budget", "الميزانية المتبقية")} · AED{" "}
            {num(budget - v.spend)}
          </p>
        </section>
        <section>
          <h3>{t("Profit sensitivity", "حساسية الربح")}</h3>
          <p>
            {t(
              "Change in retention vs. no offer, in percentage points.",
              "الزيادة في الاستبقاء بالنقاط المئوية.",
            )}
          </p>
          {[0, 2, 5, 8, 10, 15, 20, 30].map((e) => {
            const p = campaign(n, budget, cost, e, margin).profit;
            return (
              <div className="factor" key={e}>
                <span>{e} pp</span>
                <i
                  style={{
                    background: p < 0 ? "#d16b36" : "#079d84",
                    width:
                      (100 * Math.abs(p)) /
                        Math.max(
                          1,
                          v.spend,
                          Math.abs(
                            campaign(n, budget, cost, 30, margin).profit,
                          ),
                        ) +
                      "%",
                  }}
                />
                <b>{compact(p)}</b>
              </div>
            );
          })}
        </section>
      </div>
      <Optimize />
      <Decisions />
    </>
  );
}
export function Research() {
  const [threshold, set] = useState(50),
    t = useT(),
    v = model.thresholds[threshold - 5];
  return (
    <>
      <PublicStudy />
      <Notice />
      <Tuning />
      <section>
        <h3>{t("Classifier comparison", "مقارنة النماذج")}</h3>
        <p>
          {t("Stratified train / validation / test", "تدريب وتحقق واختبار")} ·{" "}
          {model.counts.join(" / ")} · {t("Test prevalence", "نسبة المغادرة")}{" "}
          {pct(model.rate)}
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Test · 0.50",
                  "ROC-AUC",
                  "Avg precision",
                  "Brier ↓",
                  "Recall",
                  "F1",
                  "Top 10% precision",
                ].map((x) => (
                  <th key={x}>{x}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(model.report).map(([name, { test: m }]) => (
                <tr key={name}>
                  <td>{t(name, arabic[name] ?? name)}</td>
                  {[m.auc, m.ap, m.brier, m.recall, m.f1, m.top].map((v, i) => (
                    <td key={i}>{v.toFixed(3)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          {t(
            "Logistic regression powers the local predictor for transparent explanations. Its 95% bootstrap AUC interval",
            "الانحدار اللوجستي مستخدم للشرح المحلي. فاصل الثقة",
          )}{" "}
          · {model.interval.map((v) => v.toFixed(3)).join(" – ")}
        </p>
      </section>
      <section>
        <h3>
          {t("Decision threshold", "عتبة القرار")} · {threshold}%
        </h3>
        <input
          aria-label="Threshold"
          type="range"
          min={5}
          max={95}
          value={threshold}
          onChange={(e) => set(+e.target.value)}
        />
        <p>
          {t(
            "Historical sensitivity analysis only. Choose any operational threshold on separate validation data.",
            "تحليل تاريخي فقط. يجب اختيار العتبة على بيانات تحقق مستقلة.",
          )}
        </p>
        <div className="grid three">
          <Metric
            title={t("Recall", "الاستدعاء")}
            value={pct(v.recall)}
            note={v.matrix[3] + t(" true positives", " حالات صحيحة")}
          />
          <Metric
            title={t("Precision", "الدقة")}
            value={pct(v.precision)}
            note={v.matrix[1] + t(" false positives", " إنذارات خاطئة")}
          />
          <Metric
            title={t("Missed churners", "حالات لم تُكتشف")}
            value={String(v.matrix[2])}
            note={v.matrix[0] + t(" true negatives", " حالات سلبية صحيحة")}
          />
        </div>
      </section>
      <div className="grid two">
        <section>
          <h3>{t("Score calibration", "معايرة الدرجات")}</h3>
          <table>
            <thead>
              <tr>
                <th>{t("Mean score", "متوسط الدرجة")}</th>
                <th>{t("Observed", "الفعلي")}</th>
                <th>N</th>
              </tr>
            </thead>
            <tbody>
              {model.bins.map((b) => (
                <tr key={b.predicted}>
                  <td>{pct(b.predicted)}</td>
                  <td>{pct(b.observed)}</td>
                  <td>{b.n}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
        <section>
          <h3>{t("Customer segments", "شرائح العملاء")} · K-means</h3>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>N</th>
                  <th>{t("Months", "الأشهر")}</th>
                  <th>{t("Charges", "الرسوم")}</th>
                  <th>{t("Churn", "المغادرة")}</th>
                </tr>
              </thead>
              <tbody>
                {model.segments.map((s, i) => (
                  <tr key={i}>
                    <td>{i + 1}</td>
                    <td>{s.count}</td>
                    <td>{num(s.tenure)}</td>
                    <td>{num(s.monthly)}</td>
                    <td>{pct(s.churn)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            {t(
              "Four exploratory clusters fitted on training features only. Table shows test-set means and observed churn. Cluster IDs have no rank.",
              "أربع مجموعات استكشافية بلا ترتيب. يوضح الجدول متوسطات الاختبار.",
            )}
          </p>
        </section>
      </div>
      <section>
        <h3>
          {t("Subgroup diagnostics · 50% threshold", "تحليل المجموعات عند ٥٠٪")}
        </h3>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>{t("Group", "الفئة")}</th>
                <th>N</th>
                <th>{t("Precision", "الدقة")}</th>
                <th>{t("Recall", "الاستدعاء")}</th>
                <th>{t("False positives", "إنذارات خاطئة")}</th>
              </tr>
            </thead>
            <tbody>
              {model.groups.map((g) => (
                <tr key={g.key + g.level}>
                  <td>
                    {t(g.key, arabic[g.key])} ·{" "}
                    {t(g.level, arabic[g.level] ?? g.level)}
                  </td>
                  <td>{g.n}</td>
                  <td>{pct(g.precision)}</td>
                  <td>{pct(g.recall)}</td>
                  <td>{g.matrix[1]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
