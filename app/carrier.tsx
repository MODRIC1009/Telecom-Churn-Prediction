import { useState } from "react";
import Papa from "papaparse";
import { carrierStudy, syntheticCarrier } from "../lib/carrier";
import { networks, codes } from "../lib/catalog";
import { download, pct, useT } from "./common";

export function CarrierLab() {
  const t = useT();
  const [result, set] = useState<ReturnType<typeof carrierStudy>>();
  const [error, fail] = useState("");
  const [demo, markDemo] = useState(false);
  const [busy, lock] = useState(false);
  const [selected, choose] = useState("ARE/du");
  const [market, provider] = selected.split("/");
  const r = result?.report;
  return (
    <section>
      <h3>{t("Carrier validation", "تقييم نموذج المشغل")}</h3>
      <p>
        {t(
          "Fit a separate 30-day churn model on authorized, de-identified records from one provider. Processing stays in this tab. The example is synthetic and cannot establish carrier performance.",
          "درّب نموذجاً منفصلاً لتوقع المغادرة خلال ٣٠ يوماً باستخدام سجلات مصرّح بها ومجهولة الهوية لمشغل واحد. المعالجة محلية والمثال اصطناعي ولا يثبت أداء المشغل.",
        )}
      </p>
      <div className="toolbar">
        <select
          aria-label={t("Template provider", "مشغل النموذج")}
          value={selected}
          disabled={busy}
          onChange={(e) => {
            choose(e.target.value);
            set(undefined);
            fail("");
          }}
        >
          {codes.flatMap((c) =>
            networks[c].map(([name]) => (
              <option key={c + name} value={c + "/" + name}>
                {c} · {name}
              </option>
            )),
          )}
        </select>
        <button
          disabled={busy}
          onClick={() => {
            fail("");
            markDemo(true);
            set(
              carrierStudy(
                syntheticCarrier(market as keyof typeof networks, provider),
              ),
            );
          }}
        >
          {t("Run synthetic study", "تشغيل الدراسة الاصطناعية")}
        </button>
        <button
          onClick={() =>
            download(
              "synthetic-template.csv",
              syntheticCarrier(market as keyof typeof networks, provider),
            )
          }
        >
          {t("Synthetic CSV ↓", "ملف اصطناعي ↓")}
        </button>
      </div>
      <details>
        <summary>{t("Prepare your cohorts", "إعداد المجموعات")}</summary>
        <p>
          {t(
            "Replace all example rows. Use one row per subscriber and a random unique anon_ token with 8–40 lowercase letters or digits after the prefix. Use YYYY-MM-DD, whole months of tenure, and prior 30-day spend in local currency, GB and ticket count. Mark churn over the following 30 days as 1 or 0. Leave blank only for future scoring.",
            "استبدل جميع الصفوف. خصص لكل مشترك رمزاً عشوائياً فريداً يبدأ بـ anon_ ثم ٨ إلى ٤٠ حرفاً إنجليزياً صغيراً أو رقماً. أدخل التاريخ YYYY-MM-DD ومدة الاشتراك بالأشهر والإنفاق بالعملة المحلية والبيانات وعدد الشكاوى خلال ٣٠ يوماً سابقة. سجل المغادرة خلال ٣٠ يوماً تالية بقيمة ١ أو ٠ واتركها فارغة للتنبؤ فقط.",
          )}
        </p>
        <p>
          {t(
            "The latest labeled date is held out. Allow 30 days between stages. Each training and test sample needs 100 rows and 10 examples of each outcome. Maximum 20,000 rows and 5 MB.",
            "آخر تاريخ مصنف مخصص للاختبار. افصل المراحل بثلاثين يوماً. يلزم لكل مجموعة ١٠٠ سجل و١٠ أمثلة من كل فئة. الحد ٢٠ ألف سجل و٥ ميغابايت.",
          )}
        </p>
      </details>
      <label>
        {t("Train and test from CSV", "تدريب واختبار من ملف CSV")}
        <input
          type="file"
          accept=".csv"
          disabled={busy}
          onChange={async (e) => {
            const file = e.target.files?.[0];
            if (!file) return;
            e.target.value = "";
            lock(true);
            markDemo(false);
            set(undefined);
            fail("");
            try {
              if (file.size > 5000000) throw Error("5 MB maximum");
              set(carrierStudy(await file.text()));
            } catch (err) {
              fail((err as Error).message);
            } finally {
              lock(false);
            }
          }}
        />
      </label>
      {error && <p role="alert">{error}</p>}
      {r && result && (
        <>
          <h3>
            {r.market} · {r.provider} ·{" "}
            {demo
              ? t("Synthetic example", "مثال اصطناعي")
              : t("Unverified input", "بيانات غير موثقة")}
          </h3>
          {demo && (
            <p className="notice">
              {t(
                "These simulated rows are identical for every provider. The provider label only checks file compatibility. For observed customer outcomes see the public Iran benchmark.",
                "السجلات الاصطناعية متماثلة لكل المشغلين. اسم المشغل لاختبار توافق الملف فقط. للاطلاع على نتائج فعلية راجع دراسة إيران.",
              )}{" "}
              <a href="#research">{t("Open benchmark", "عرض الدراسة")} ↗</a>
            </p>
          )}
          <p>
            {t("Training rows", "سجلات التدريب")} {r.training} · {r.testDate} ·{" "}
            {r.events}/{r.tested} {t("churned", "غادروا")}
          </p>
          <p>
            ROC AUC {r.auc.toFixed(3)} · Brier {r.brier.toFixed(4)} ·{" "}
            {t("Constant baseline", "خط الأساس الثابت")} {r.baseline.toFixed(4)}
          </p>
          <p>
            {t("Mean prediction", "متوسط التوقع")} {pct(r.predicted)} ·{" "}
            {t("Observed", "الفعلي")} {pct(r.observed)}
          </p>
          <p>
            {r.brier < r.baseline
              ? t(
                  "Lower squared error than the training churn rate on this sample only.",
                  "خطأ تربيعي أقل من معدل المغادرة في التدريب لهذه العينة فقط.",
                )
              : t(
                  "No improvement over the baseline. Treat scores as experimental.",
                  "لا تحسن عن خط الأساس. النتائج تجريبية.",
                )}
          </p>
          <div className="toolbar">
            <button
              onClick={() =>
                download(
                  demo ? "synthetic-study.csv" : "unverified-study.csv",
                  Papa.unparse([
                    { source: demo ? "synthetic" : "unverified", ...r },
                  ]),
                )
              }
            >
              {t("Study report ↓", "تقرير الدراسة ↓")}
            </button>
            {!!result.scores.length && (
              <button
                onClick={() =>
                  download(
                    demo ? "synthetic-risk.csv" : "experimental-risk.csv",
                    Papa.unparse(
                      result.scores.map((row) => ({
                        ...row,
                        source: demo ? "synthetic" : "unverified",
                      })),
                    ),
                  )
                }
              >
                {t("Experimental scores", "نتائج تجريبية")} (
                {result.scores.length}) ↓
              </button>
            )}
            <button onClick={() => set(undefined)}>
              {t("Clear study", "مسح الدراسة")}
            </button>
          </div>
        </>
      )}
    </section>
  );
}
