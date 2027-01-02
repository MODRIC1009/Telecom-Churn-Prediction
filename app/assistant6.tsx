import { useState, useEffect, useRef } from "react";
import Papa from "papaparse";
import { num, useT } from "./common";
import deep from "../lib/deep6.json";
const library = [
  [
    "economy price competition migration carrier",
    "economy",
    "Simulate a price cut against two adaptive fictional operators with quarterly responses.",
    "محاكاة خصم في سوق افتراضي.",
  ],
  [
    "optimal placement energy carbon coverage place new radio stations base stations tower sites",
    "placement",
    "Find where to place radio stations. Compare five algorithms against an integer coverage optimum and check resilience.",
    "مقارنة خمسة مناهج لتوزيع المواقع.",
  ],
  [
    "global subscriptions mobile broadband countries comparison",
    "world",
    "Compare thirty markets from World Bank indicators. Missing observations are excluded.",
    "مقارنة ثلاثين سوقاً حسب البنك الدولي.",
  ],
  [
    "database SQL parquet import data",
    "query",
    "Load local tables, compare models and export analytical results.",
    "تحليل الملفات محلياً ومقارنة النماذج.",
  ],
  [
    "online stream events incremental learning",
    "stream",
    "Replay synthetic incidents with incremental updates and cumulative Brier loss.",
    "محاكاة أحداث مع تعلم تدريجي.",
  ],
  [
    "models transfer research papers experts",
    "papers",
    "Explore feature transfer and annual growth benchmarks.",
    "استكشف دراسات النقل والتنبؤ.",
  ],
  [
    "conformal uncertainty coverage guarantee prediction sets نطاق التغطية التنبؤ",
    "neural",
    "Split conformal prediction uses an independent logistic calibration partition. The displayed coverage is marginal.",
    "التغطية المعروضة إجمالية وتعتمد على عينة معايرة منفصلة.",
  ],
  [
    "survival time until churn duration cancel months competing risks البقاء أشهر مدة",
    "neural",
    "Tenure reconstructs illustrative survival curves. The sample lacks actual future event times and competing causes.",
    "تعتمد المنحنيات على مدة الاشتراك ولا تتوفر أوقات المغادرة المستقبلية.",
  ],
  [
    "transformer tabnet graph ensemble stack neural deep benchmark accuracy ranking نموذج عميق دقة",
    "neural",
    "The same IBM test partition compares six methods. FT-Transformer test AUC is " +
      deep.models["FT-Transformer"].auc.toFixed(3) +
      ".",
    "مقارنة ستة نماذج على عينة اختبار موحدة.",
  ],
  [
    "outage infrastructure placement site terrain population traffic simulator city tower city blackout أبراج انقطاع مدينة سكان",
    "terrain",
    "The city twin uses WorldPop estimates and simulated sites with a fixed capacity. Real coverage cannot be inferred.",
    "يستخدم التوأم الحضري تقديرات السكان ومواقع محاكاة.",
  ],
  [
    "privacy disclosure noise federated epsilon sensitive private خصوصية ضوضاء",
    "privacy",
    "The six clients are simulated tenure groups. The noise demonstration is educational and provides no privacy guarantee.",
    "العملاء الستة مجموعات افتراضية. التجربة لا تضمن الخصوصية.",
  ],
  [
    "shift drift monitor calibration PSI performance leakage errors degradation انحراف تسرب",
    "drift",
    "Compare risk distributions before interpreting changes in labeled outcomes. Check exact copies of the label.",
    "قارن توزيع المخاطر وافحص تسرب التسميات أولاً.",
  ],
  [
    "profit investment sensitivity stress strategy financial ROI competitor pricing competitor أرباح استراتيجية",
    "strategy",
    "The strategy room discounts five years of hypothetical cash flows at 8% across 800 paths.",
    "تستخدم المحاكاة ٨٠٠ مسار لمدة خمس سنوات بمعدل خصم ٨٪.",
  ],
  [
    "DQN Thompson policy reinforcement bandit reward action agent مكافأة سياسة",
    "policy",
    "DQN and contextual Thompson sampling compete on shared synthetic shocks. Compare spend as well as retention.",
    "قارن سياسات التعلم المعزز ضمن صدمات افتراضية مشتركة.",
  ],
  [
    "power sample size statistical bootstrap probability significant bayesian experiment إحصاء تجربة",
    "tests",
    "The experiment lab estimates posterior probabilities, bootstrap intervals and multiple-test adjusted p-values.",
    "يحسب المختبر الاحتمالات البايزية وفترات الثقة وتصحيح الاختبارات.",
  ],
  [
    "cause causal call retention uplift randomized treatment trial Orange effect أثر استبقاء",
    "causal",
    "Orange Belgium randomized call assignment. Its 95% interval includes zero.",
    "تجربة بلجيكية عشوائية ويشمل النطاق الصفر.",
  ],
  [
    "cell records historical coverage network density GSM LTE الخلايا",
    "cells",
    "Cell records come from a 2021 snapshot. The map does not locate individual physical towers.",
    "الخريطة تعتمد على بيانات عام ٢٠٢١ وليست مواقع أبراج فعلية.",
  ],
];
const tokens = (s: string) =>
  s
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((x) => x.length > 1);
export function retrieve(s: string) {
  const concepts: Record<string, string> = {
    dropout: "survival",
    duration: "survival",
    reliability: "coverage",
    precision: "accuracy",
    blackout: "outage",
    disruption: "outage",
    spending: "investment",
    pricing: "strategy",
    confidentiality: "privacy",
    confidential: "privacy",
    anomaly: "drift",
    payoff: "reward",
    experimentation: "experiment",
    towers: "tower",
    الربحية: "أرباح",
    مخاطر: "التنبؤ",
    انقطاع: "outage",
    شبكات: "شبكة",
    العينة: "تجربة",
  };
  const keys = new Set(tokens(s).flatMap((w) => [w, concepts[w] || w]));
  return library
    .map((row) => {
      const words = new Set(tokens(row[0] + " " + row[2] + " " + row[3]));
      const score =
        [...keys].filter(
          (k) =>
            words.has(k) &&
            ![
              "what",
              "the",
              "how",
              "does",
              "and",
              "are",
              "to",
              "is",
              "in",
              "of",
              "for",
              "can",
              "do",
              "use",
              "من",
              "في",
              "هل",
              "عن",
            ].includes(k),
        ).length / Math.sqrt(words.size);
      return { row, score };
    })
    .filter((r) => r.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 3);
}
export default function AssistantTools({
  query,
  ask,
  read,
}: {
  query: string;
  ask: (q: string) => void;
  read: string;
}) {
  const t = useT(),
    [message, msg] = useState(""),
    [table, load] = useState<string[][]>([]),
    [statement, write] = useState(""),
    [column, set] = useState(""),
    [result, show] = useState("");
  const hits = retrieve(query);
  const [semantic, rank] = useState<{ q: string; ids: number[] }>({
    q: "",
    ids: [],
  });
  const [loading, wait] = useState(false),
    worker = useRef<Worker | null>(null);
  useEffect(() => () => worker.current?.terminate(), []);
  function search() {
    const w = (worker.current ??= new Worker("/assistant.js", {
      type: "module",
    }));
    wait(true);
    msg("");
    const fail = () => {
      wait(false);
      msg(
        t(
          "Local embeddings unavailable. Keyword matches remain visible.",
          "البحث الدلالي غير متاح.",
        ),
      );
    };
    w.onerror = fail;
    w.onmessage = ({ data }) => {
      if (data.error) return fail();
      if (data.matches) {
        rank({ q: query, ids: data.matches.map((a: { i: number }) => a.i) });
        wait(false);
      }
    };
    w.postMessage({
      search: [query, ...library.map((a) => a[0] + " " + a[2])],
    });
  }
  const voice = t("en-US", "ar-SA");
  async function dictate() {
    const R =
      (window as any).SpeechRecognition ||
      (window as any).webkitSpeechRecognition;
    try {
      if (
        !R?.available ||
        (await R.available({ langs: [voice], processLocally: true })) !==
          "available"
      )
        throw Error();
      const r = new R();
      if (!("processLocally" in r)) throw Error();
      r.lang = voice;
      r.processLocally = true;
      r.onresult = (e: any) => {
        ask(e.results[0][0].transcript);
        msg("");
      };
      r.onerror = () => msg(t("Voice input unavailable", "الإملاء غير متاح"));
      r.onend = () => msg("");
      r.start();
      msg(t("Listening locally…", "استماع محلي…"));
    } catch {
      msg(
        t(
          "On-device speech recognition is unavailable for this language.",
          "التعرف المحلي غير متوفر لهذه اللغة.",
        ),
      );
    }
  }
  function speak() {
    const api = window.speechSynthesis;
    const v = api
      ?.getVoices()
      .find((v) => v.localService && v.lang.startsWith(voice.slice(0, 2)));
    if (!v)
      return msg(
        t(
          "No installed local voice for this language.",
          "لا يوجد صوت محلي لهذه اللغة.",
        ),
      );
    api.cancel();
    const a = new SpeechSynthesisUtterance(read);
    a.voice = v;
    a.lang = v.lang;
    api.speak(a);
    msg("");
  }
  function evaluate() {
    const h = table[0],
      q = statement.toLowerCase(),
      index = h.findIndex((x) =>
        tokens(q.replaceAll("_", "")).includes(
          x.toLowerCase().replaceAll("_", ""),
        ),
      );
    const j = index >= 0 ? index : h.indexOf(column);
    const values = table
      .slice(1)
      .map((r) => r[j]?.trim())
      .filter((x) => x !== undefined && x !== "" && Number.isFinite(+x))
      .map(Number);
    if (!values.length)
      return show(t("Choose a numeric column.", "اختر عموداً رقمياً."));
    const op = /max|highest|largest|أعلى/.test(q)
      ? "MAX"
      : /min|lowest|أقل/.test(q)
        ? "MIN"
        : /sum|total|مجموع/.test(q)
          ? "SUM"
          : /count|عدد/.test(q)
            ? "COUNT"
            : "AVG";
    const sum = values.reduce((a, b) => a + b, 0);
    const n =
      op === "COUNT"
        ? values.length
        : op === "MAX"
          ? Math.max(...values)
          : op === "MIN"
            ? Math.min(...values)
            : op === "SUM"
              ? sum
              : sum / values.length;
    set(h[j]);
    show(op + "(" + h[j] + ") = " + num(n) + " · n = " + values.length);
  }
  return (
    <>
      <div className="flex5">
        <a href="#oracle">
          {t(
            "Compare GCC indicators in Oracle",
            "مقارنة مؤشرات الخليج في أوراكل",
          )}
        </a>
        <button onClick={dictate}>{t("Dictate locally", "إملاء محلي")}</button>
        {read && (
          <button onClick={speak}>{t("Read answer", "قراءة الإجابة")}</button>
        )}
        <small>{message}</small>
      </div>
      <div className="flex5">
        <a href="#query">{t("Open local analytics", "تحليل البيانات")}</a>
        <button disabled={!query.trim() || loading} onClick={search}>
          {loading
            ? "…"
            : t("Semantic search · English · ~55 MB", "بحث دلالي بالإنجليزية")}
        </button>
      </div>
      {semantic.q === query &&
        semantic.ids.map((i) => (
          <p key={i}>
            <a href={"#" + library[i][1]}>{library[i][1]} ↗</a>{" "}
            {t(library[i][2], library[i][3])}
          </p>
        ))}
      {hits.map(({ row }) => (
        <div className="panel5" key={row[0]}>
          {t(row[2], row[3])} <a href={"#" + row[1]}>{row[1]} ↗</a>
        </div>
      ))}
      <details>
        <summary>
          {t("Ask about a de-identified CSV", "اسأل عن ملف منزوع الهوية")}
        </summary>
        <p>
          {t(
            "Local only. Choose a numeric column and ask for mean, sum, count, minimum or maximum. Other requests default to mean. Numeric values only.",
            "اختر عموداً رقمياً لطلب المتوسط أو المجموع أو العدد أو الحد الأدنى أو الأعلى.",
          )}
        </p>
        <input
          type="file"
          aria-label="Assistant CSV"
          accept=".csv"
          onChange={async (e) => {
            const f = e.target.files?.[0];
            load([]);
            show("");
            if (!f) return;
            try {
              if (f.size > 2000000) throw Error();
              const p = Papa.parse<string[]>(await f.text(), {
                skipEmptyLines: "greedy",
              });
              if (
                p.errors.length ||
                p.data.length < 2 ||
                p.data.length > 30001 ||
                p.data[0].length > 100 ||
                new Set(p.data[0]).size !== p.data[0].length
              )
                throw Error();
              load(p.data);
              set(p.data[0][0]);
            } catch {
              show(
                t(
                  "Check CSV format, headers and 2 MB limit.",
                  "تحقق من تنسيق الملف.",
                ),
              );
            }
          }}
        />
        {table.length > 0 && (
          <div className="flex5">
            <select
              aria-label="Metric column"
              value={column}
              onChange={(e) => set(e.target.value)}
            >
              {table[0].map((a) => (
                <option key={a}>{a}</option>
              ))}
            </select>
            <input
              aria-label="CSV query"
              value={statement}
              onChange={(e) => write(e.target.value)}
            />
            <button onClick={evaluate}>{t("Run locally", "تنفيذ محلي")}</button>
            <button
              onClick={() => {
                load([]);
                write("");
                show("");
              }}
            >
              {t("Clear file", "مسح")}
            </button>
          </div>
        )}
        <output>{result}</output>
      </details>
    </>
  );
}
