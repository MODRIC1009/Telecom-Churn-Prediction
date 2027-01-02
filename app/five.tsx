import { useMemo, useState } from "react";
import dynamic from "next/dynamic";
import { Code } from "../lib/catalog";
import { Country, download, useT, pct, num } from "./common";
import study from "../lib/orange.json";
import prod from "../public/champion.json";
import transfer from "../lib/transfer.json";
import { scenario } from "../lib/cohorts";
import Copilot from "./copilot";
const Cellmap = dynamic(() => import("./cellmap"));
export function Stats({ values }: { values: [string, string | number][] }) {
  return (
    <div className="stat5">
      {values.map(([k, v]) => (
        <div key={k}>
          <small>{k}</small>
          <b>{v}</b>
        </div>
      ))}
    </div>
  );
}
export function Slider({
  label,
  v,
  set,
  max,
  min = 0,
  step = 1,
}: {
  label: string;
  v: number;
  set: (v: number) => void;
  max: number;
  min?: number;
  step?: number;
}) {
  return (
    <label>
      {label} · {v}
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        value={v}
        step={step}
        onChange={(e) => set(+e.target.value)}
      />
    </label>
  );
}
function Table({
  cols,
  rows,
}: {
  cols: string[];
  rows: (number | string)[][];
}) {
  return (
    <div className="sheet5">
      <table>
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) => (
                <td key={j}>{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
const pp = (v: number) => (v * 100).toFixed(2) + " pp";
function Causal() {
  const t = useT(),
    [name, choose] = useState<keyof typeof study.models>("DR"),
    [reach, set] = useState(30),
    [cost, setCost] = useState(3),
    [value, setValue] = useState(250);
  const { gain, radius } = study.models[name],
    i = reach / 5;
  const profit = gain.map((v, j) => (value * v - (cost * j) / 20) * 1000);
  const best = profit.indexOf(Math.max(...profit)),
    limit = Math.max(...gain.map(Math.abs), 0.0001);
  const y = (v: number) => 120 - (v / limit) * 102;
  return (
    <>
      <section className="card">
        <span className="pill5">Orange Belgium · Verhelst et al.</span>
        <h2>
          {t(
            "Did call assignment improve retention?",
            "هل زاد تخصيص مكالمات الاستبقاء من الاحتفاظ؟",
          )}
        </h2>
        <Stats
          values={[
            [t("Control churn", "المغادرة دون تدخل"), pct(study.rates[0])],
            [t("Assigned churn", "المغادرة مع التخصيص"), pct(study.rates[1])],
            [t("Retention effect", "أثر الاحتفاظ"), pp(study.effect)],
            [
              "95% CI",
              pp(study.effect - study.margin) +
                " … " +
                pp(study.effect + study.margin),
            ],
          ]}
        />
        <p>
          {t(
            "The interval crosses zero. This trial cannot establish an average benefit. Assignment to a call list does not imply a completed call.",
            "يشمل النطاق الصفر. لا تثبت التجربة فائدة في المتوسط. التخصيص لا يعني إتمام المكالمة.",
          )}
        </p>
        <small>
          {t(
            "Two months · 11,896 high-risk customers · 9,010 assigned · 2,886 controls. Belgian experiment only. Individual response types cannot be observed.",
            "شهران · ١١٨٩٦ عميلاً مرتفعي المخاطر في بلجيكا فقط. لا يمكن رصد الاستجابة الفردية البديلة.",
          )}{" "}
          <a href="https://arxiv.org/abs/2312.07206">{t("Study", "الدراسة")}</a>{" "}
          ·{" "}
          <a href="https://github.com/TheoVerhelst/Churn-Uplift-Dataset-Paper">
            CC BY-NC-ND · Verhelst, Mercier, Shrestha & Bontempi
          </a>
        </small>
      </section>
      <section className="card">
        <h2>
          {t(
            "Incremental retention per 1,000 eligible",
            "الأثر الإضافي لكل ألف مؤهل",
          )}
        </h2>
        <div className="flex5">
          {Object.keys(study.models).map((k) => (
            <button
              className={name === k ? "primary" : ""}
              key={k}
              onClick={() => choose(k as typeof name)}
            >
              {k}
            </button>
          ))}
        </div>
        <svg
          viewBox="0 0 640 252"
          className="chart5"
          aria-label="Doubly robust cumulative gain"
        >
          <path d="M20 120H620" stroke="currentColor" opacity=".3" />
          <path
            d={"M20 120L620 " + y(gain[20])}
            stroke="#8298ac"
            strokeDasharray="6 4"
          />
          <polyline
            points={gain.map((v, j) => [20 + 30 * j, y(v)].join(",")).join(" ")}
            stroke="#248ec7"
            strokeWidth="4"
            fill="none"
          />
          <circle cx={20 + 30 * i} cy={y(gain[i])} r="7" fill="#f29832" />
          <text x="20" y="247" fill="currentColor">
            0%
          </text>
          <text x="576" y="247" fill="currentColor">
            100%
          </text>
        </svg>
        <small>
          {t(
            "Solid line shows estimated additional retention by targeting depth. Dashed line is random selection. Negative gain means possible harm. Results are exploratory.",
            "الخط المتصل لتقدير الاستبقاء الإضافي والمتقطع للاختيار العشوائي. القيم السلبية تعني احتمال الضرر. النتائج استكشافية.",
          )}
        </small>
        <div className="flex5">
          <Slider
            label={t("Reach %", "الوصول %")}
            v={reach}
            set={set}
            max={100}
            step={5}
          />
          <Slider
            label={t("Cost per assignment", "تكلفة التخصيص")}
            v={cost}
            set={setCost}
            max={30}
          />
          <Slider
            label={t("Value retained", "القيمة المحتفظ بها")}
            v={value}
            set={setValue}
            max={1500}
            step={25}
          />
        </div>
        <Stats
          values={[
            [
              t("Incremental", "إضافي"),
              num(gain[i] * 1000) + " ± " + num(radius[i] * 1000),
            ],
            [t("Net units", "صافي الوحدات"), num(profit[i])],
            [t("Best observed reach", "أفضل وصول مرصود"), best * 5 + "%"],
          ]}
        />
        <small>
          {t(
            "Pointwise approximate 95% margin. Includes the zero-contact option. The observed optimum uses the evaluation sample and needs a fresh trial.",
            "هامش تقريبي ٩٥٪ يتضمن خيار عدم التواصل. يحتاج الخيار الأفضل إلى تجربة جديدة.",
          )}
        </small>
        <Table
          cols={[t("Estimator", "المقدر"), "AUUC", "Qini"]}
          rows={Object.entries(study.models).map(([k, m]) => [
            k,
            m.auuc.toFixed(5),
            m.qini.toFixed(5),
          ])}
        />
        <small>
          {t("Held out", "عينة الاختبار")} · {study.test} · DR = doubly robust ·
          Forest = honest effect forest
        </small>
      </section>
    </>
  );
}
function Cohort({ code }: { code: Code }) {
  const t = useT(),
    [rolling, r] = useState(55),
    [fee, f] = useState(0),
    [seed, s] = useState(42),
    a = useMemo(
      () => scenario(code, rolling, fee, seed),
      [code, rolling, fee, seed],
    );
  return (
    <>
      <section className="card">
        <span className="pill5">
          {t("Synthetic profiles only", "ملفات اصطناعية فقط")}
        </span>
        <h2>
          {t("1,200 simulated accounts", "١٢٠٠ حساب محاكى")} · {code}
        </h2>
        <p>
          {t(
            "2025 mobile and fixed subscriptions per resident anchor the scenario. Service mix and billing assumptions are illustrative. Scores are not measured GCC churn.",
            "نسب اشتراكات ٢٠٢٥ للسكان مرجع للمحاكاة. الفواتير والخدمات افتراضية. المخاطر ليست قياسات خليجية.",
          )}
        </p>
        <Stats
          values={[
            [t("Mobile per resident", "المحمول للفرد"), num(a.lines)],
            [t("Fixed per resident", "الثابت للفرد"), num(a.broad)],
            [t("Assumed internet mix", "نسبة الإنترنت المفترضة"), pct(a.share)],
          ]}
        />
        <div className="flex5">
          <Slider
            label={t("Monthly contracts %", "عقود شهرية %")}
            v={rolling}
            set={r}
            max={100}
          />
          <Slider
            label={t("Bill shift in model units", "تغير الفاتورة")}
            v={fee}
            set={f}
            min={-20}
            max={20}
          />
          <Slider
            label={t("Random seed", "البذرة")}
            v={seed}
            set={s}
            min={1}
            max={99}
          />
        </div>
        <Stats
          values={[
            [t("Simulator mean risk", "متوسط مخاطر المحاكي"), pct(a.risk)],
            [t("Original predictor", "المتنبئ الأصلي"), pct(a.baseline)],
            [t("Difference", "الفرق"), pp(a.risk - a.baseline)],
          ]}
        />
        {a.bins.map((n, i) => (
          <div key={i} className="bar5">
            <span>
              {10 * i}–{10 * i + 10}%
            </span>
            <i>
              <i style={{ width: pct(n / Math.max(...a.bins)) }} />
            </i>
            <b>{n}</b>
          </div>
        ))}
        <div className="flex5">
          <button
            className="primary"
            onClick={() =>
              download(
                "synthetic-" + code + ".csv",
                [
                  "market,origin,months,bill,contract,internet,risk,original",
                  ...a.rows,
                ].join("\n"),
              )
            }
          >
            {t("Export synthetic CSV", "تصدير المحاكاة")}
          </button>
          <a href="#pipeline">{t("Inspect model", "فحص النموذج")}</a>
        </div>
      </section>
      <section className="card">
        <h2>{t("Transfer across benchmarks", "النقل بين مجموعات البيانات")}</h2>
        <p>
          {t(
            "Only tenure in months is shared. The adapted fit reweights six-month bins to the target training mix. Different churn definitions limit transfer. Lower Brier is better.",
            "مدة الاشتراك هي المتغير المشترك. تُعدّل الأوزان وفق فترات ستة أشهر. اختلاف تعريف المغادرة يحد من قابلية النقل.",
          )}
        </p>
        <Table
          cols={[
            t("Training → test", "التدريب ← الاختبار"),
            t("Reweighted", "معدل"),
            "N",
            "AUC",
            "Brier",
          ]}
          rows={transfer.map((v) => [
            v.source + " → " + v.target,
            v.adapted ? "✓" : "—",
            v.n,
            v.auc.toFixed(3),
            v.brier.toFixed(4),
          ])}
        />
        <a href="#research">IBM · UCI Iran</a>
      </section>
    </>
  );
}
function Operations() {
  const t = useT(),
    url = "https://github.com/MODRIC1009/Telecom-Churn-Prediction";
  return (
    <section className="card">
      <span className="pill5">
        {t("Simulator champion", "نموذج المحاكاة المعتمد")} · C {prod.C}
      </span>
      <h2>{t("Release evidence", "أدلة الإصدار")}</h2>
      <p>
        {t(
          "Weekly IBM source check. A new digest triggers four logistic fits. Validation Brier selects a candidate. Test quality, age-group calibration and drift control promotion. The original predictor is isolated.",
          "فحص أسبوعي لمصدر IBM. تغير البصمة يؤدي لتدريب أربعة نماذج. جودة الاختبار ومعايرة العمر والانحراف تتحكم بالترقية. المتنبئ الأصلي مستقل.",
        )}
      </p>
      <Stats
        values={[
          ["ROC AUC", prod.test.auc.toFixed(4)],
          ["Brier", prod.test.brier.toFixed(4)],
          [t("Calibration gap", "فجوة المعايرة"), pct(prod.test.gap)],
          [t("Worst age gap", "أكبر فجوة عمرية"), pct(prod.test.group)],
          [t("Max mean shift", "أقصى انحراف"), num(prod.drift)],
        ]}
      />
      <p>
        {t("Fit / validation / test", "تدريب / تحقق / اختبار")} ·{" "}
        {prod.splits.join(" / ")}
      </p>
      <Table
        cols={["C", "Validation AUC", "Brier", "Gap", "Max age gap"]}
        rows={prod.trials.map((v) => [
          v.C,
          v.auc.toFixed(4),
          v.brier.toFixed(4),
          pct(v.gap),
          pct(v.group),
        ])}
      />
      <p>
        {t("Source fingerprint", "بصمة المصدر")} · <code>{prod.source}</code>
      </p>
      <div className="flex5">
        <a href={url + "/actions/workflows/champion.yml"}>
          {t("Pipeline history", "سجل التشغيل")}
        </a>
        <a href={url + "/commits/main/public/champion.json"}>
          {t("Model versions", "إصدارات النماذج")}
        </a>
        <a href="#cohorts">{t("Simulate", "محاكاة")}</a>
      </div>
    </section>
  );
}
export default function Five({
  id,
  code,
  pick,
}: {
  id: string;
  code: Code;
  pick: (c: Code) => void;
}) {
  return (
    <div className="five">
      {["cells", "cohorts", "copilot"].includes(id) && (
        <div>
          <Country code={code} onChange={pick} />
        </div>
      )}
      {id === "cells" ? (
        <Cellmap key={code} code={code} />
      ) : id === "causal" ? (
        <Causal />
      ) : id === "cohorts" ? (
        <Cohort code={code} />
      ) : id === "pipeline" ? (
        <Operations />
      ) : (
        <Copilot code={code} />
      )}
    </div>
  );
}
