import { useState } from "react";
import { useT, pct, num, download } from "./common";
import study from "../lib/public-benchmark.json";
import Papa from "papaparse";

export function PublicStudy() {
  const t = useT();
  const [method, select] = useState<keyof typeof study.models>("boosting");
  const [index, set] = useState(9);
  const model = study.models[method];
  const [threshold, alerts, hits] = model.levels[index];
  const falseAlarms = alerts - hits;
  const misses = study.events - hits;
  const exportRows = Object.entries(study.models).flatMap(([name, m]) =>
    m.levels.map(([cut, n, tp]) => ({
      dataset: "UCI Iranian Churn (2020)",
      doi: "10.24432/C5JW3Z",
      method: name,
      rows: study.rows,
      events: study.events,
      threshold_pct: cut,
      alerts: n,
      true_positive: tp,
      false_positive: n - tp,
      false_negative: study.events - tp,
      true_negative: study.rows - study.events - n + tp,
      roc_auc: m.auc,
      average_precision: m.ap,
      brier: m.brier,
    })),
  );
  return (
    <section>
      <div className="row">
        <h3>
          {t("Public churn benchmark · Iran", "معيار المغادرة المفتوح · إيران")}
        </h3>
        <button
          onClick={() =>
            download("uci-churn-results.csv", Papa.unparse(exportRows))
          }
        >
          {t("Results CSV ↓", "النتائج CSV ↓")}
        </button>
      </div>
      <p>
        {t(
          "Independent research using 3,150 records from one Iranian telecom company. Nine months of activity predict churn status at month 12. These results apply only to this dataset.",
          "دراسة مستقلة على ٣١٥٠ سجلاً من شركة اتصالات إيرانية. تُستخدم تسعة أشهر من النشاط لتوقع حالة المغادرة في الشهر الثاني عشر. تخص النتائج هذه البيانات فقط.",
        )}
      </p>
      <div className="toolbar">
        <select
          aria-label={t("Benchmark model", "نموذج المقارنة")}
          value={method}
          onChange={(e) => select(e.target.value as keyof typeof study.models)}
        >
          <option value="boosting">
            {t("Gradient boosting", "التعزيز التدريجي")}
          </option>
          <option value="logistic">
            {t("Logistic regression", "الانحدار اللوجستي")}
          </option>
        </select>
        <label>
          {t("Alert threshold", "حد التنبيه")} · {threshold}%
          <input
            aria-label={t("Benchmark threshold", "حد المقارنة")}
            type="range"
            min={0}
            max={18}
            step={1}
            value={index}
            onChange={(e) => set(+e.target.value)}
          />
        </label>
      </div>
      <div className="grid three">
        {[
          ["ROC AUC", model.auc.toFixed(3)],
          [t("Average precision", "متوسط الدقة"), pct(model.ap)],
          ["Brier", model.brier.toFixed(4)],
        ].map(([title, value]) => (
          <div key={title}>
            <small>{title}</small>
            <h2 dir="ltr">{value}</h2>
          </div>
        ))}
      </div>
      <div aria-live="polite">
        <p>
          <strong>
            {num(alerts)} {t("alerts", "تنبيه")}
          </strong>{" "}
          · {num(hits)} {t("correct", "صحيح")} · {num(falseAlarms)}{" "}
          {t("false alarms", "إنذار خاطئ")} · {num(misses)}{" "}
          {t("missed churners", "حالة مغادرة فائتة")}
        </p>
        <p>
          {t("Precision", "الدقة")} {alerts ? pct(hits / alerts) : "—"} ·{" "}
          {t("Recall", "الاستدعاء")} {pct(hits / study.events)} ·{" "}
          {t("Observed churn", "المغادرة الفعلية")}{" "}
          {pct(study.events / study.rows)}
        </p>
      </div>
      <details>
        <summary>{t("Method and limitations", "المنهج والقيود")}</summary>
        <p>
          {t(
            "Every prediction is out of fold. Five folds keep identical profiles together across 2,785 distinct feature combinations. The nine inputs describe usage, billing, tenure, complaints and call quality. Age, activity status and calculated customer value are excluded. No customer IDs or calendar dates are available to test performance on later cohorts.",
            "كل توقع خارج مجموعة التدريب. تُجمع الملفات المتطابقة في نفس الجزء ضمن خمسة أجزاء و٢٧٨٥ تركيبة. تشمل المدخلات الاستخدام والفواتير والمدة والشكاوى وجودة المكالمات. تم استبعاد العمر والحالة وقيمة العميل. لا توجد معرفات أو تواريخ لاختبار مجموعات زمنية لاحقة.",
          )}
        </p>
        <p>
          {t("Training prevalence baseline", "خط أساس معدل التدريب")} · Brier{" "}
          {study.baselineBrier.toFixed(4)} ·{" "}
          {t(
            "Lower is better. The threshold is exploratory.",
            "الأقل أفضل. حد التنبيه استكشافي.",
          )}
        </p>
      </details>
      <small>
        <a href="https://doi.org/10.24432/C5JW3Z">
          Iranian Churn (2020) · UCI Machine Learning Repository ↗
        </a>{" "}
        · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
      </small>
    </section>
  );
}
