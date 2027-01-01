"use client";
import { useState } from "react";
import { useT, download, num, pct, panel, compact } from "./common";
import { Code, markets, networks } from "../lib/catalog";
import { plans } from "../lib/plans";
import { campaign, score, example } from "../lib/score";
import research from "../lib/frontier.json";
import projections from "../lib/horizon.json";
import coverage from "../lib/coverage.json";
type Session = { prompt: (q: string) => Promise<string>; destroy: () => void };
type InBrowser = {
  availability: () => Promise<string>;
  create: () => Promise<Session>;
};
export function LocalWriter({ facts }: { facts: string }) {
  const t = useT(),
    [text, show] = useState(""),
    [busy, set] = useState(false);
  async function run() {
    const api = (
      globalThis as typeof globalThis & { LanguageModel?: InBrowser }
    ).LanguageModel;
    let session: Session | undefined;
    set(true);
    try {
      if (!api || (await api.availability()) !== "available") throw Error();
      session = await api.create();
      show(
        await session.prompt(
          "Write two short English sentences explaining these computed facts. Keep all units. Use only the facts supplied. Do not infer causality. " +
            facts,
        ),
      );
    } catch {
      show(
        t(
          "An installed browser model is unavailable. Local calculation is still active.",
          "النموذج المحلي غير متاح. الحسابات المحلية متاحة.",
        ),
      );
    } finally {
      session?.destroy();
      set(false);
    }
  }
  return (
    <div className="toolbar">
      <button disabled={busy} onClick={run}>
        {busy
          ? t("Writing…", "قيد الكتابة")
          : t("Summarize with installed browser AI", "تلخيص بنموذج المتصفح")}
      </button>
      <small>
        {t(
          "Optional English draft · verify against the calculation. No model download.",
          "مسودة إنجليزية اختيارية. راجع الحساب. لا تنزيل للنموذج.",
        )}
      </small>
      {text && <p>{text}</p>}
    </div>
  );
}
export function useReport(
  code: Code,
  year: number,
  metric: number,
  label: string,
) {
  const t = useT(),
    name = t(markets[code][0], markets[code][1]),
    v = panel[code][year][metric],
    previous = panel[code][year - 1]?.[metric],
    a = projections.models["Median ensemble"][code][0],
    top = research.table.slice().sort((a, b) => b.ap - a.ap)[0],
    sample = campaign(8000, 100000, 20, 8, 350),
    fees = plans.filter((p) => p.c === code && !p.visitor),
    sorted = networks[code].map(([brand]) =>
      [brand, fees.filter((r) => r.brand === brand).length].join(" · "),
    ),
    count = coverage.rows.filter((r) => r[0] === code).length;
  return [
    [
      t("Executive summary", "الملخص التنفيذي"),
      name +
        " · " +
        label +
        " · " +
        year +
        "\n" +
        (v === null
          ? t("This observation is missing.", "القيمة غير متاحة.")
          : num(v) +
            (previous
              ? " · " +
                pct(v / previous - 1) +
                " " +
                t("relative to the preceding year.", "مقارنة بالعام السابق.")
              : "")) +
        "\n" +
        t(
          "Source: World Bank / ITU, CC BY 4.0.",
          "المصدر البنك الدولي والاتحاد الدولي للاتصالات.",
        ),
    ],
    [
      t("Operator inventory", "قائمة المشغلين"),
      t(
        "Dated domestic plan examples in the current catalogue. Counts are not market shares.",
        "عدد العروض المحلية المؤرخة في الكتالوج الحالي. ليست حصص سوقية.",
      ) +
        "\n" +
        sorted.join("\n"),
    ],
    [
      t("Forecast and uncertainty", "التوقع وعدم اليقين"),
      t(
        "2026 mobile subscriptions, using observations through 2025.",
        "توقع اشتراكات الجوال لعام ٢٠٢٦ استناداً إلى بيانات حتى ٢٠٢٥.",
      ) +
        "\n" +
        t("Median ensemble", "وسيط النماذج") +
        " · " +
        compact(a.value) +
        "\n" +
        t("Historical error range", "نطاق الخطأ التاريخي") +
        " · " +
        compact(a.lower) +
        " – " +
        compact(a.upper) +
        "\nMAE " +
        compact(a.mae) +
        " · n=" +
        a.count,
    ],
    [
      t("Model validation", "تقييم النماذج"),
      t(
        "Separate sample outside the GCC. Highest pooled average precision over five profile-grouped test folds.",
        "عينة منفصلة خارج الخليج. أعلى متوسط دقة في خمسة اختبارات مجمعة حسب الملف.",
      ) +
        "\n" +
        top.name +
        " · AP " +
        top.ap.toFixed(3) +
        " · ROC AUC " +
        top.auc.toFixed(3) +
        "\n" +
        t(
          "The live logistic predictor remains a research tool.",
          "المتنبئ اللوجستي المباشر أداة بحثية.",
        ),
    ],
    [
      t("Retention scenario", "سيناريو الاستبقاء"),
      t(
        "Illustrative budget AED 100,000, cost AED 20 per contact, assumed 8-point lift, AED 350 margin.",
        "ميزانية افتراضية ١٠٠ ألف درهم، تكلفة ٢٠ لكل اتصال، زيادة ٨ نقاط وهامش ٣٥٠ درهماً.",
      ) +
        "\n" +
        num(sample.contacts) +
        " " +
        t("contacts", "اتصال") +
        " · " +
        num(sample.saved) +
        " " +
        t("incremental saves", "حالة استبقاء إضافية") +
        " · AED " +
        num(sample.profit) +
        " " +
        t("simulated profit", "ربح محاكى"),
    ],
    [
      t("Evidence and limitations", "الأدلة والقيود"),
      count +
        " " +
        t(
          "national coverage observations across the archive. Verify prices with the provider. Use a randomized pilot before committing a retention budget.",
          "سجل تغطية وطنية في الأرشيف. تحقق من الأسعار لدى المشغل وأجر تجربة عشوائية قبل تخصيص الميزانية.",
        ) +
        "\nhttps://gulfsignal.vercel.app/#sources\nhttps://github.com/MODRIC1009/Telecom-Churn-Prediction/tree/main/docs",
    ],
  ];
}
export function Executive({ sections }: { sections: string[][] }) {
  const t = useT(),
    [open, toggle] = useState(false);
  const stamp = new Date().toISOString().slice(0, 10);
  return (
    <section className="executive">
      <div className="row">
        <h3>{t("Executive report", "التقرير التنفيذي")}</h3>
        <button aria-expanded={open} onClick={() => toggle(!open)}>
          {open
            ? t("Close report", "إغلاق التقرير")
            : t("Read report", "قراءة التقرير")}
        </button>
        <button
          onClick={() =>
            download(
              "GulfSignal-" + stamp + ".md",
              new Blob(
                [
                  "# GulfSignal · " +
                    stamp +
                    "\n\n" +
                    sections
                      .map(
                        ([h, s]) =>
                          "## " + h + "\n\n" + s.replaceAll("\n", "  \n"),
                      )
                      .join("\n\n"),
                ],
                { type: "text/markdown" },
              ),
            )
          }
        >
          {t("Download report", "تنزيل التقرير")}
        </button>
      </div>
      <div className={open ? "" : "onlyPrint"}>
        <p>{stamp}</p>
        {sections.map(([h, s]) => (
          <div key={h} style={{ breakInside: "avoid" }}>
            <h3>{h}</h3>
            <p style={{ whiteSpace: "pre-line", overflowWrap: "anywhere" }}>
              {s}
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}
export function extraQuery(input: string, code: Code, ar: boolean) {
  const text = input.toLowerCase();
  if (/campaign|budget|retention|ميزانية|حملة/.test(text)) {
    const budget = Math.min(
        10000000,
        Number(text.replaceAll(",", "").match(/[0-9]+/)?.[0] || 100000),
      ),
      r = campaign(8000, budget, 20, 8, 350);
    return (
      (ar ? "محاكاة · ميزانية " : "Simulation · budget ") +
      num(budget) +
      " AED · " +
      r.contacts +
      (ar ? " اتصال · ربح " : " contacts · profit ") +
      num(r.profit) +
      " AED · " +
      (ar
        ? "٨٠٠٠ مؤهل، تكلفة ٢٠، أثر ٨ نقاط وهامش ٣٥٠"
        : "8,000 eligible, cost 20, lift 8 pp, margin 350")
    );
  }
  if (/risk|predict|churn|مغادرة|خطر/.test(text)) {
    const r = score(example),
      k = Object.entries(r.terms).sort(
        (a, b) => Math.abs(b[1]) - Math.abs(a[1]),
      )[0];
    return (
      (ar ? "المثال الافتراضي · خطر " : "Default sample profile · risk ") +
      pct(r.risk) +
      " · " +
      (ar ? "أكبر مساهمة " : "Largest contribution ") +
      k[0] +
      " " +
      k[1].toFixed(2) +
      " log odds"
    );
  }
  if (/forecast|outlook|توقع/.test(text)) {
    const year = Number(text.match(/20(?:2[6-9]|30)/)?.[0] || 2026),
      r = projections.models["Median ensemble"][code][year - 2026];
    return (
      code +
      " · " +
      year +
      " · " +
      (ar ? "توقع اشتراكات الجوال " : "Mobile projection ") +
      compact(r.value) +
      " [" +
      compact(r.lower) +
      " – " +
      compact(r.upper) +
      "]"
    );
  }
  return "";
}
