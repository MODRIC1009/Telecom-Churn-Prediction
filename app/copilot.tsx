import AssistantTools, { retrieve } from "./assistant6";
import { useEffect, useRef, useState } from "react";
import { Code, codes, markets } from "../lib/catalog";
import { panel, num, useT, download } from "./common";
import trial from "../lib/orange.json";
import model from "../public/champion.json";
type Brief = { question: string; lines: string[]; url: string; ai?: boolean };
export default function Copilot({ code }: { code: Code }) {
  const t = useT(),
    [q, set] = useState(""),
    [history, save] = useState<Brief[]>([]),
    [status, msg] = useState(""),
    [busy, lock] = useState(false),
    [large, selectModel] = useState(false),
    worker = useRef<Worker | null>(null);
  useEffect(() => () => worker.current?.terminate(), []);
  function ask(question: string, ai = false) {
    if (!question.trim() || busy) return;
    const prompt = question.trim().replace(/\s+/g, " ").slice(0, 300);
    const prev = history[0];
    const combined = prompt + " " + (prev?.question || "");
    const find = (s: string) =>
      codes.filter((c) =>
        [
          c,
          markets[c][0],
          markets[c][1],
          c === "ARE" ? "UAE" : c === "SAU" ? "Saudi" : markets[c][0],
          c === "ARE" ? "الإمارات" : c === "SAU" ? "السعودية" : markets[c][1],
        ].some((a) =>
          /^[A-Z]{3}$/.test(a)
            ? s
                .toUpperCase()
                .split(/[^A-Z]+/)
                .includes(a)
            : s.toLowerCase().includes(a.toLowerCase()),
        ),
      );
    const scope = find(prompt).length
      ? find(prompt)
      : /\b(gcc|all)\b|الخليج|كل/i.test(prompt)
        ? codes
        : find(combined).length
          ? find(combined)
          : [code];
    const fixed = /fixed|broadband|الثابت|ثابت/i.test(prompt),
      i = fixed ? 1 : 0;
    const causal = /call|campaign|retention|اتصال|استبقاء|حملة/i.test(prompt);
    const risk = /model|churn|predict|نموذج|مغادرة/i.test(prompt);
    const rows = scope
      .map((c) => {
        const a = panel[c][2025][i]!,
          b = panel[c][2024][i];
        return { c, a, g: b ? 100 * (a / b - 1) : null };
      })
      .sort((a, b) => b.a - a.a);
    const lines = causal
      ? [
          t(
            "Belgium only. The trial assigned 9,010 people to a call list.",
            "بلجيكا فقط. تم تخصيص ٩٠١٠ أشخاص لقائمة الاتصال.",
          ),
          t("Retention difference", "فرق الاحتفاظ") +
            " " +
            (trial.effect * 100).toFixed(2) +
            " ± " +
            (trial.margin * 100).toFixed(2) +
            " pp (95%)",
          t(
            "The interval includes zero. Test a holdout before spending.",
            "النطاق يشمل الصفر. اختبر مجموعة ضابطة قبل الإنفاق.",
          ),
        ]
      : risk
        ? [
            t(
              "Simulator benchmark only. GCC risk is unverified.",
              "اختبار للمحاكي فقط. المخاطر الخليجية غير مثبتة.",
            ),
            "IBM · AUC " +
              model.test.auc.toFixed(3) +
              " · Brier " +
              model.test.brier.toFixed(4),
            t(
              "Inspect calibration before using a threshold.",
              "افحص المعايرة قبل اختيار العتبة.",
            ),
          ]
        : rows.map(({ c, a, g }) =>
            [
              t(markets[c][0], markets[c][1]),
              "2025",
              fixed
                ? t("Fixed broadband", "النطاق الثابت")
                : t("Mobile subscriptions", "اشتراكات المحمول"),
              num(a),
              g === null
                ? "—"
                : g.toFixed(2) + "% " + t("vs 2024", "مقارنة بعام ٢٠٢٤"),
            ].join(" · "),
          );
    const docs = retrieve(prompt);
    const grounded =
      docs.length > 0 &&
      !causal &&
      !/mobile|fixed|broadband|compare|قارن|اشتراكات/i.test(prompt);
    const item = {
      question: prompt,
      lines: grounded ? docs.map((d) => t(d.row[2], d.row[3])) : lines,
      url: grounded
        ? "#" + docs[0].row[1]
        : causal
          ? "#causal"
          : risk
            ? "#pipeline"
            : "#overview",
    };
    set("");
    save([item, ...history].slice(0, 10));
    msg("");
    if (!ai) return;
    lock(true);
    try {
      const w = (worker.current ??= new Worker("/assistant.js", {
        type: "module",
      }));
      const fail = () => {
        msg(
          t(
            "Local model unavailable. Verified results remain available.",
            "النموذج غير متاح. النتائج المحسوبة متوفرة.",
          ),
        );
        lock(false);
        w.terminate();
        worker.current = null;
      };
      w.onerror = fail;
      w.onmessage = ({ data }) => {
        if (data.storage === false) return;
        if (data.error) return fail();
        if (data.progress != null) {
          msg(
            data.progress === 100
              ? t("Organizing evidence…", "تنظيم الأدلة…")
              : num(data.progress) + "%",
          );
          return;
        }
        const index = Number(String(data.answer).match(/[1-6]/)?.[0]) - 1;
        if (
          Number.isInteger(index) &&
          index >= 0 &&
          index < item.lines.length
        ) {
          const sorted = [
            item.lines[index],
            ...item.lines.filter((_, j) => j !== index),
          ];
          save(
            [
              {
                ...item,
                url: grounded ? "#" + docs[index].row[1] : item.url,
                lines: sorted,
                ai: true,
              },
              ...history,
            ].slice(0, 10),
          );
          msg(
            t(
              "Local model selected the lead fact.",
              "اختار النموذج المحلي المعلومة الأولى.",
            ),
          );
        } else
          msg(t("Using the verified order.", "تم استخدام الترتيب الأصلي."));
        lock(false);
      };
      msg(t("Preparing local model…", "تحضير النموذج المحلي…"));
      w.postMessage({
        large,
        lang: t("English", "Arabic"),
        facts:
          prompt + "\n" + item.lines.map((l, i) => i + 1 + ". " + l).join("\n"),
      });
    } catch {
      lock(false);
      msg(
        t(
          "Use calculated answers on this device.",
          "استخدم الإجابات المحسوبة.",
        ),
      );
    }
  }
  return (
    <section className="card">
      <span className="pill5">Qwen2.5 · INT8</span>{" "}
      <select
        aria-label="Local model"
        disabled={busy}
        value={large ? "large" : "standard"}
        onChange={(e) => {
          worker.current?.terminate();
          worker.current = null;
          selectModel(e.target.value === "large");
          msg("");
        }}
      >
        <option value="standard">0.5B · ~550 MB</option>
        <option value="large">1.5B · ~1.62 GB</option>
      </select>
      <h2>{t("Ask about the evidence", "اسأل عن الأدلة")}</h2>
      <p>
        {t(
          "Compare mobile or fixed subscriptions, inspect churn metrics or review retention calls. Follow up with a different metric. Other market questions default to mobile subscriptions.",
          "قارن اشتراكات المحمول أو الثابت وافحص النموذج أو حملات الاستبقاء. الافتراضي اشتراكات المحمول.",
        )}
      </p>
      <div className="flex5">
        {[
          t("Compare UAE and Saudi Arabia", "قارن الإمارات والسعودية"),
          t("Fixed broadband across GCC", "الثابت في الخليج"),
          t("Do retention calls work?", "هل تنجح حملات الاستبقاء؟"),
          t("Churn model", "نموذج المغادرة"),
        ].map((s) => (
          <button key={s} disabled={busy} onClick={() => ask(s)}>
            {s}
          </button>
        ))}
      </div>
      <form
        className="flex5"
        onSubmit={(e) => {
          e.preventDefault();
          ask(q);
        }}
      >
        <input
          className="ask5"
          maxLength={300}
          placeholder={t("Ask about a market…", "اسأل عن سوق…")}
          aria-label="Question"
          value={q}
          onChange={(e) => set(e.target.value)}
        />
        <button className="primary" disabled={busy || !q.trim()}>
          {t("Calculate", "احسب")}
        </button>
        <button
          type="button"
          disabled={busy || !q.trim()}
          onClick={() => ask(q, true)}
        >
          {t("Brief with local AI", "ملخص بالذكاء المحلي")}
        </button>
      </form>
      <AssistantTools
        query={q}
        ask={set}
        read={history[0]?.lines.join(". ") || ""}
      />
      <small>
        {t(
          "Optional AI downloads the selected model (about 550 MB or 1.62 GB on high-memory devices) from Hugging Face and this site. The model chooses the opening fact. Code supplies every figure. Questions stay on this device. Offline reuse depends on browser storage.",
          "التنزيل الاختياري نحو ٥٥٠ ميغابايت أو ١٫٦٢ غيغابايت. يختار النموذج أول معلومة وتحسب البرمجيات الأرقام. تبقى الأسئلة على الجهاز.",
        )}
      </small>
      <p role="status">{status}</p>
      <div className="flex5">
        {busy ? (
          <button
            onClick={() => {
              worker.current?.terminate();
              worker.current = null;
              lock(false);
              msg("");
            }}
          >
            {t("Stop", "توقف")}
          </button>
        ) : (
          history.length > 0 && (
            <>
              <button onClick={() => save([])}>
                {t("Clear session", "مسح الجلسة")}
              </button>
              <button
                onClick={() =>
                  download(
                    "brief.md",
                    history
                      .map(
                        (h) =>
                          h.lines.join("\n\n") +
                          "\n\nhttps://gulfsignal.vercel.app/" +
                          h.url,
                      )
                      .join("\n\n"),
                  )
                }
              >
                {t("Export briefing", "تصدير الملخص")}
              </button>
            </>
          )
        )}
      </div>
      {history.map((h, i) => (
        <div className="panel5" key={i}>
          <h3>{h.question}</h3>
          {h.lines.map((l, j) => (
            <div key={j}>
              <p>
                {h.ai && j === 0 ? "✦ " : ""}
                {l}
              </p>
              {h.url === "#overview" && (
                <meter
                  style={{ width: "100%" }}
                  min="0"
                  max="1"
                  value={
                    Number(l.split(" · ")[3].replaceAll(",", "")) /
                    Math.max(
                      ...h.lines.map((v) =>
                        Number(v.split(" · ")[3].replaceAll(",", "")),
                      ),
                    )
                  }
                />
              )}
            </div>
          ))}
          <a href={h.url}>{t("View evidence", "عرض الأدلة")} ↗</a>
        </div>
      ))}
    </section>
  );
}
