import { useState } from "react";
import { useT } from "./common";
import audit from "../lib/registry.json";
export function Engineering() {
  const t = useT(),
    [step, show] = useState(0);
  const nodes = [
    [
      t("Inputs", "المدخلات"),
      t(
        "Market, price and customer research datasets follow separate paths. Daily provider checks never train the churn model.",
        "للأسواق والأسعار وعينات العملاء مسارات منفصلة. فحص الأسعار لا يدرّب النموذج.",
      ),
      "data",
    ],
    [
      t("Validation", "التحقق"),
      t(
        "The audit checks sample fingerprints, required metrics, prediction parity and held-out counts.",
        "يفحص التدقيق بصمة العينة والمقاييس وتطابق التنبؤات وأعداد الاختبار.",
      ),
      "tests",
    ],
    [
      t("Training", "التدريب"),
      t(
        "Python estimates models offline. The registry compares validation Brier scores. A reviewer controls promotion.",
        "تدريب محلي ببايثون ومقارنة درجات براير. الترقية تتطلب مراجعة.",
      ),
      "backend",
    ],
    [
      t("Inference", "التنبؤ"),
      t(
        "A small coefficient array supports browser scoring. File contents remain in the current tab.",
        "يعتمد التنبؤ على معاملات محلية. تبقى الملفات في علامة التبويب.",
      ),
      "lib",
    ],
    [
      t("Release", "الإصدار"),
      t(
        "GitHub checks the export. Vercel hosts static assets and the offline worker. Each commit identifies a recovery point.",
        "يفحص غيت هب التصدير وتستضيف فيرسل الملفات. كل تعديل نقطة استعادة.",
      ),
      ".github/workflows",
    ],
  ];
  return (
    <section>
      <small className="tag3">GulfSignal 4.0</small>
      <h2>{t("Explore the engineering", "البنية الهندسية")}</h2>
      <div className="toolbar">
        {nodes.map(([k], i) => (
          <button key={k} aria-pressed={step === i} onClick={() => show(i)}>
            0{i + 1} · {k}
          </button>
        ))}
      </div>
      <p>{nodes[step][1]}</p>
      <a
        href={
          "https://github.com/MODRIC1009/Telecom-Churn-Prediction/tree/main/" +
          nodes[step][2]
        }
      >
        {nodes[step][2]} ↗
      </a>
      <p>
        {t("Production", "الإنتاج")} · {audit.incumbent} ·{" "}
        {t("Validation leader", "الأفضل في التحقق")} · {audit.challenger} · Δ
        Brier {audit.validationGain.toFixed(5)}
      </p>
      <details>
        <summary>{t("Release fingerprints", "بصمات الإصدار")}</summary>
        {Object.entries(audit.artifacts).map(([f, h]) => (
          <div className="stack3" key={f}>
            {f}
            <small style={{ overflowWrap: "anywhere" }}>{h}</small>
          </div>
        ))}
      </details>
      <div className="toolbar">
        <a href="https://github.com/MODRIC1009/Telecom-Churn-Prediction/actions">
          {t("Test runs", "الاختبارات")}
        </a>{" "}
        ·{" "}
        <a href="https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/main/docs/ROADMAP.md">
          {t("Release notes", "سجل الإصدار")}
        </a>
      </div>
    </section>
  );
}
