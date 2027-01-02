import { useEffect, useState } from "react";
import {
  ArrowRight,
  ChartNoAxesCombined,
  FlaskConical,
  Landmark,
  Download,
  FolderOpen,
  Feather,
} from "lucide-react";
import { Code, markets } from "../lib/catalog";
import {
  Case10,
  active10,
  evidence10,
  encode10,
  newCase10,
  readCase10,
  route10,
  paths10,
  stops10,
} from "../lib/case10";
import { download, useT } from "./common";

function go(c: Case10, step: number) {
  const s = { ...c, step };
  window.gsCase10 = s;
  location.hash = route10(s) + "?case=10&market=" + s.market;
}
export function Journeys({ code }: { code: Code }) {
  const t = useT(),
    [notice, text] = useState(""),
    [ready, setReady] = useState(false),
    [resume, set] = useState<Case10>(),
    [calm, mode] = useState(false);
  useEffect(() => {
    setReady(true);
    set(window.gsCase10);
    mode(document.documentElement.classList.contains("calm10"));
  }, []);
  async function load(f?: File) {
    if (!f) return;
    try {
      if (f.size > 65536) throw Error();
      const c = readCase10(await f.text());
      go(c, c.step);
    } catch {
      text(
        t(
          "Scenario rejected. Check the schema, decision limits and evidence references. Your current session is unchanged.",
          "رُفض الملف. راجع الإصدار والحدود والمصادر. لم تتغير الجلسة.",
        ),
      );
    }
  }
  const routes = [
    [
      t("Compare markets", "مقارنة الأسواق"),
      t(
        "Trace a GCC indicator from its source to a city scenario.",
        "تتبع مؤشراً خليجياً من مصدره إلى محاكاة المدينة.",
      ),
    ],
    [
      t("Evaluate a model", "تقييم نموذج"),
      t(
        "Inspect calibration, error costs and limits on transfer.",
        "راجع المعايرة وتكلفة الأخطاء وحدود التعميم.",
      ),
    ],
    [
      t("Plan an investment", "تخطيط استثمار"),
      t(
        "Test an outage and weigh capacity against downside risk.",
        "اختبر انقطاعاً وقارن السعة بمخاطر الخسارة.",
      ),
    ],
  ];
  return (
    <div className="journeys10">
      <div className="actions10">
        <h2>{t("Guided journeys", "مسارات موجهة")}</h2>
        {resume && (
          <button onClick={() => go(resume, resume.step)}>
            {t("Resume", "متابعة")} · {resume.market}
          </button>
        )}
        {ready && (
          <label className="file10">
            <FolderOpen size={15} />
            {t("Import scenario", "استيراد سيناريو")}
            <input
              aria-label={t("Import scenario", "استيراد سيناريو")}
              type="file"
              accept=".json"
              onChange={(e) => {
                load(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </label>
        )}
        <button
          aria-pressed={calm}
          onClick={() => {
            mode(!calm);
            document.documentElement.classList.toggle("calm10", !calm);
            try {
              localStorage.setItem("gsCalm10", calm ? "0" : "1");
            } catch {}
          }}
        >
          <Feather size={15} />
          {t("Reduce motion", "تقليل الحركة")}
        </button>
      </div>
      {notice && <p role="alert">{notice}</p>}
      <div className="trips10">
        {routes.map(([name, body], i) => {
          const Icon = [ChartNoAxesCombined, FlaskConical, Landmark][i];
          return (
            <button key={i} onClick={() => go(newCase10(code, i), 0)}>
              <span>
                <Icon size={20} /> 0{i + 1} <ArrowRight size={16} />
              </span>
              <strong>{name}</strong>
              <small>{body}</small>
            </button>
          );
        })}
      </div>
      <p>
        {t(
          "Export before refreshing or starting another journey. Scenarios include your decision notes.",
          "صدّر الملف قبل التحديث أو بدء مسار آخر. يتضمن الملف ملاحظات القرارات.",
        )}{" "}
        <a href="https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/main/docs/V10.md">
          {t("Release guide", "دليل الإصدار")} ↗
        </a>
      </p>
    </div>
  );
}
export function CaseRail({ route }: { route: string }) {
  const t = useT(),
    [, refresh] = useState(0);
  useEffect(() => {
    const fn = () => refresh((x) => x + 1);
    window.addEventListener("case10", fn);
    return () => window.removeEventListener("case10", fn);
  }, []);
  if (
    !route.includes("case=10") ||
    typeof window === "undefined" ||
    window.top !== window
  )
    return null;
  const c = active10();
  if (!c)
    return (
      <a href="#overview">
        {t(
          "Return to the overview to import your saved scenario.",
          "عد إلى النظرة العامة لاستيراد الملف.",
        )}
      </a>
    );
  const id = stops10.indexOf(route.slice(1).split("?")[0]),
    step = paths10[c.journey].indexOf(id);
  if (step < 0) return null;
  const names = [
    t("Oracle", "أوراكل"),
    t("Universe", "الشبكة"),
    t("Scientist", "الباحث"),
    t("Arena", "الإدارة"),
    t("Studio", "الاستوديو"),
  ];
  const prompts = [
    t(
      "Compare markets. Selecting one market sets the simulation location before the first committed quarter.",
      "قارن الأسواق. يحدد اختيار سوق واحدة موقع المحاكاة قبل اعتماد الربع الأول.",
    ),
    t(
      "Compare service before and after an outage. The seed carries into a new game. Capacity units differ between labs.",
      "قارن الخدمة قبل الانقطاع وبعده. تنتقل البذرة إلى لعبة جديدة وتختلف وحدات السعة.",
    ),
    t(
      "Check the error trade-off. IBM results cannot predict the selected carrier’s performance.",
      "راجع تكلفة الخطأ. نتائج عينة IBM لا تتنبأ بأداء مشغل خليجي.",
    ),
    t(
      "Commit a plan or keep a preview. Values use fictional units and 32 simulated paths.",
      "اعتمد خطة أو احتفظ بمعاينة. القيم افتراضية عبر ٣٢ مساراً.",
    ),
    t(
      "Compare the saved views. Pane edits are temporary. Use the steps above to update the scenario.",
      "قارن العروض المحفوظة. تعديلات اللوحات مؤقتة. حدّث السيناريو عبر الخطوات أعلاه.",
    ),
  ];
  return (
    <div className="rail10">
      <div className="actions10">
        {paths10[c.journey].map((k, i) => (
          <button
            key={k}
            aria-current={i === step ? "step" : undefined}
            onClick={() => {
              if (i !== step) go(c, i);
            }}
          >
            {i + 1} · {names[k]}
          </button>
        ))}
      </div>
      <p aria-live="polite">
        <strong>
          {t(...(markets[c.market].slice(0, 2) as [string, string]))} ·{" "}
          {step + 1}/5
        </strong>
        　{prompts[id]}
      </p>
      <div className="actions10">
        {step > 0 && (
          <button onClick={() => go(c, step - 1)}>
            {t("Back one step", "الخطوة السابقة")}
          </button>
        )}
        {step < 4 ? (
          <button className="primary" onClick={() => go(c, step + 1)}>
            {t("Continue to", "تابع إلى")} {names[paths10[c.journey][step + 1]]}{" "}
            <ArrowRight size={15} />
          </button>
        ) : (
          <a href="#overview">{t("Finish journey", "إنهاء المسار")}</a>
        )}
        <button
          onClick={() =>
            download(
              "GulfSignal-10-" + c.market + ".json",
              new Blob([encode10({ ...c, step })], {
                type: "application/json",
              }),
            )
          }
        >
          <Download size={14} />
          {t("Export scenario", "تصدير السيناريو")}
        </button>
      </div>
      <details>
        <summary>
          {t("Evidence and settings", "المصادر والإعدادات")} · {c.market} ·{" "}
          {c.oracle.year} · {t("Seed", "البذرة")} {c.universe.seed} · Q
          {c.arena.turns.length}/8
        </summary>
        <p>
          {t(
            "These workspaces share context. Each simulation uses its own assumptions. Committed quarters lock the game market. Refresh clears this journey.",
            "تشترك المساحات في السياق ولكل محاكاة افتراضاتها. يثبت السوق عند اعتماد الأرباع. التحديث يمسح المسار.",
          )}
        </p>
        {evidence10(c).map((x) => (
          <p key={x.id} dir="ltr">
            <strong>{x.id}</strong> · {x.source} · {x.period?.join("–") ?? "—"}{" "}
            · {x.unit} · {x.limits}
          </p>
        ))}
      </details>
    </div>
  );
}
