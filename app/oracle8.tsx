import { active10, record10 } from "../lib/case10";
import { useState, useEffect } from "react";
import { codes, Code, markets } from "../lib/catalog";
import {
  metrics,
  interpret,
  investigate,
  monitor,
  Request8,
} from "../lib/oracle8";
import { download, Flag, num, useT } from "./common";
import { ArrowRight, Download, ScanLine } from "lucide-react";

export default function Oracle({ code }: { code: Code }) {
  const t = useT(),
    name = (c: Code) => t(markets[c][0], markets[c][1]),
    label = (m: number) => t(metrics[m][0], metrics[m][1]);
  const [query, type] = useState(""),
    [error, warn] = useState(false);
  const [history, save] = useState<Request8[]>([
    active10()?.oracle ?? {
      year: 2025,
      base: 2024,
      scope: codes,
      metric: 0,
      sort: "level",
    },
  ]);
  const r = history[0],
    { rows, observed, source } = investigate(r),
    scan = monitor(r.year),
    flags = scan.filter((s) => s.flag);
  const focused =
    r.scope.length === 1 && r.sort === "change" && r.base === r.year - 1
      ? scan.find((x) => x.c === r.scope[0] && x.metric === r.metric)
      : undefined;
  useEffect(
    () =>
      record10(
        "oracle",
        r,
        r.scope.length === 1 && !active10()?.arena.turns.length
          ? r.scope[0]
          : undefined,
      ),
    [r],
  );
  const amount = (v: number | null) => (v === null ? "—" : num(v));
  const range = Math.max(...observed.map((x) => Math.abs(x.score!)), 0.00001);
  const time = (s: Request8) =>
    s.sort === "change" ? s.base + " → " + s.year : String(s.year);
  function run(next: Request8 | null) {
    warn(!next);
    if (next) {
      save([next, ...history].slice(0, 8));
      type("");
    }
  }
  const basket = r.metric >= 5;
  const examples = [
    t("GCC mobile 2025", "الخليج محمول ٢٠٢٥"),
    t("UAE vs Saudi broadband 2024", "الإمارات السعودية ثابت ٢٠٢٤"),
    t("GCC mobile price 2025", "الخليج سعر المحمول ٢٠٢٥"),
    t("GCC population growth 2020 to 2025", "نمو السكان الخليج ٢٠٢٠ ٢٠٢٥"),
  ];
  const best = observed.filter((x) => x.score === observed[0].score);
  const summary = best.length
    ? best.map((x) => name(x.c)).join(" · ") + "  " + amount(best[0].score)
    : t("No observations", "لا توجد بيانات");
  return (
    <div className="oracle8">
      <div className="ask8">
        <small>
          GULFSIGNAL / ORACLE &nbsp; · &nbsp;{" "}
          {t("LOCAL ANALYSIS", "تحليل محلي")}
        </small>
        <h2>{t("What changed across the Gulf?", "ما الذي تغير في الخليج؟")}</h2>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            run(interpret(query, r));
          }}
        >
          <input
            maxLength={180}
            value={query}
            onChange={(e) => type(e.target.value)}
            aria-label={t("Market question", "سؤال السوق")}
            placeholder={t(
              "Compare GCC mobile growth from 2020 to 2025",
              "قارن نمو المحمول في الخليج من ٢٠٢٠ إلى ٢٠٢٥",
            )}
          />
          <button type="submit">
            {t("Analyse", "تحليل")} <ArrowRight size={16} />
          </button>
        </form>
        <div className="chips8">
          {examples.map((q) => (
            <button key={q} onClick={() => run(interpret(q, r))}>
              {q}
            </button>
          ))}
        </div>
        <p>
          {t(
            "Use a GCC market, one indicator and up to two years. Follow-ups reuse the previous selection. Questions stay in this tab.",
            "اختر سوقاً خليجية ومؤشراً وسنة أو سنتين. تستخدم أسئلة المتابعة التحديد السابق وتبقى في علامة التبويب.",
          )}
        </p>
        {error && (
          <p role="alert">
            {t(
              "Unsupported question. Try a sample above. Annual data spans 2000–2025. Price baskets cover 2025 only. No carrier churn or causal estimates.",
              "سؤال غير مدعوم. جرب مثالاً أعلاه. البيانات السنوية من ٢٠٠٠ إلى ٢٠٢٥ والأسعار لعام ٢٠٢٥ فقط. لا تتوفر تقديرات سببية أو تسرب للمشغلين.",
            )}
          </p>
        )}
      </div>
      <div className="grid8">
        <section className="card">
          <div className="chips8">
            <select
              aria-label={t("Indicator", "المؤشر")}
              value={r.metric}
              onChange={(e) => {
                const metric = +e.target.value;
                run({
                  ...r,
                  metric,
                  ...(metric >= 5
                    ? { year: 2025, base: 2024, sort: "level" as const }
                    : {}),
                });
              }}
            >
              {metrics.map((_, i) => (
                <option key={i} value={i}>
                  {label(i)}
                </option>
              ))}
            </select>
            <select
              aria-label={t("Observation year", "سنة الرصد")}
              value={r.year}
              disabled={basket}
              onChange={(e) => {
                const year = +e.target.value;
                run({ ...r, year, base: year - 1, sort: "level" });
              }}
            >
              {Array.from({ length: 26 }, (_, i) => (
                <option key={i}>{2025 - i}</option>
              ))}
            </select>
            <button onClick={() => run({ ...r, scope: codes })}>
              {t("All GCC", "كل الخليج")}
            </button>
            <button onClick={() => run({ ...r, scope: [code] })}>
              {name(code)}
            </button>
            {!basket && r.year > 2000 && (
              <button
                aria-pressed={r.sort === "change"}
                onClick={() =>
                  run({ ...r, sort: r.sort === "change" ? "level" : "change" })
                }
              >
                {t("Absolute change", "الفرق بالقيمة")}
              </button>
            )}
          </div>
          <h3>
            {label(r.metric)} · <bdi>{time(r)}</bdi>
          </h3>
          <small>
            {observed.length}/{rows.length} {t("reported", "متاح")} ·{" "}
            {basket
              ? t("Lowest cost share first", "الأقل تكلفة أولاً")
              : r.sort === "change"
                ? t("Largest increase first", "أكبر زيادة أولاً")
                : t("Highest first", "الأعلى أولاً")}
          </small>
          <h2 aria-live="polite">{summary}</h2>
          {focused && (
            <div className="context8">
              <b>{t("Historical comparison", "المقارنة التاريخية")}</b>
              <p>
                {t("Median annual change", "وسيط التغير السنوي")}{" "}
                <bdi>{amount(focused.typical)}</bdi> · {focused.n}{" "}
                {t("prior differences", "فروق سابقة")}
              </p>
              <p>
                {t("Median absolute deviation", "وسيط الانحراف المطلق")}{" "}
                <bdi>{amount(focused.mad)}</bdi> · z ={" "}
                <bdi>{amount(focused.z)}</bdi>
              </p>
              <a href={"#world?market=" + focused.c}>
                {t("Inspect the market series", "مراجعة بيانات السوق")} ↗
              </a>
            </div>
          )}
          {rows.map((x) => (
            <div key={x.c} className="bar8">
              <span>
                <Flag c={x.c} /> {name(x.c)}
              </span>
              <div>
                <i
                  style={{
                    width: (Math.abs(x.score ?? 0) / range) * 100 + "%",
                    background: (x.score ?? 0) < 0 ? "#c05a20" : undefined,
                  }}
                />
              </div>
              <b dir="ltr">
                {x.score === null ? t("Missing", "غير متاح") : amount(x.score)}
              </b>
            </div>
          ))}
          <p>
            {basket
              ? t(
                  "A smaller share indicates greater affordability. These are national baskets, not individual offers.",
                  "تشير الحصة الأقل إلى قدرة أكبر على تحمل التكلفة. هذه سلال وطنية.",
                )
              : r.sort === "change"
                ? t(
                    "End minus start in the original units. Bars show magnitude. Negative values indicate declines.",
                    "الفرق بين النهاية والبداية بالوحدة الأصلية. تعرض الأشرطة حجم التغير.",
                  )
                : t(
                    "Missing observations stay outside the ranking. Subscriptions can exceed the number of people.",
                    "تستبعد القيم المفقودة من الترتيب. يمكن أن تتجاوز الاشتراكات عدد السكان.",
                  )}
          </p>
          <details>
            <summary>{t("Inspect calculations", "تفاصيل الحساب")}</summary>
            {rows.map((x) => (
              <p key={x.c} dir="ltr">
                {x.c} · {x.current ?? "—"}
                {r.sort === "change" &&
                  " − " + (x.prior ?? "—") + " = " + (x.change ?? "—")}
              </p>
            ))}
          </details>
          <p>
            <a href={source.link} target="_blank" rel="noreferrer">
              {basket ? "ITU" : "World Bank"} ↗ {source.indicator}
            </a>{" "}
            · {source.updated}
          </p>
          <button
            onClick={() =>
              download(
                "GulfSignal-Oracle.json",
                new Blob(
                  [
                    JSON.stringify(
                      {
                        version: 8,
                        request: r,
                        indicator: metrics[r.metric],
                        rows,
                        source,
                        monitor: {
                          year: r.year,
                          checks: scan,
                          threshold: 3.5,
                          method:
                            "0.67448975 * (annual change - past median) / past MAD",
                          sources: metrics
                            .slice(0, 5)
                            .map(
                              (_, metric) =>
                                investigate({ ...r, metric }).source,
                            ),
                        },
                      },
                      null,
                      2,
                    ),
                  ],
                  { type: "application/json" },
                ),
              )
            }
          >
            <Download size={15} /> {t("Export evidence", "تصدير الأدلة")}
          </button>
        </section>
        <section className="card">
          <ScanLine size={22} />
          <h3>
            {t("GCC change monitor", "مراقبة التغير الخليجي")} · {r.year}
          </h3>
          <h2>
            {flags.length} {t("for review", "للمراجعة")}
          </h2>
          <p>
            {scan.filter((x) => x.z !== null).length}/30{" "}
            {t(
              "scored across five indicators. The largest deviations appear first. A dot marks a score above the review threshold.",
              "تم تقييمها عبر خمسة مؤشرات. تظهر أكبر الانحرافات أولاً وتشير النقطة إلى تجاوز حد المراجعة.",
            )}
          </p>
          {scan
            .filter((x) => x.z !== null)
            .slice(0, Math.max(4, flags.length))
            .map((x) => (
              <button
                className="finding8"
                key={x.c + x.metric}
                onClick={() =>
                  run({
                    year: r.year,
                    base: r.year - 1,
                    scope: [x.c],
                    metric: x.metric,
                    sort: "change",
                  })
                }
              >
                <span>
                  {x.c} · {label(x.metric)}
                </span>
                <b dir="ltr">
                  {x.flag ? "● " : ""}
                  {amount(x.z)}
                </b>
              </button>
            ))}
          <details>
            <summary>{t("How the scores work", "طريقة التقييم")}</summary>
            <p>
              {t(
                "Each annual difference is compared with the median of up to eight previous differences in the same market. Modified z = 0.67449 × deviation / median absolute deviation. At least five prior differences and positive dispersion are required. Flag at |z| ≥ 3.5. Small spreads can exaggerate scores.",
                "يقارن الفرق السنوي بوسيط ثمانية فروق سابقة بحد أدنى خمسة. نضرب الانحراف في 0.67449 ونقسمه على وسيط الانحراف المطلق الموجب. حد التنبيه 3.5 بالقيمة المطلقة. قد يزيد التشتت الصغير الدرجة.",
              )}
            </p>
          </details>
          <h3>{t("Recent analyses", "التحليلات الأخيرة")}</h3>
          {history.slice(1, 5).map((s, i) => (
            <button className="finding8" key={i} onClick={() => run(s)}>
              {s.scope.length === 6 ? "GCC" : s.scope.join(" / ")} ·{" "}
              {label(s.metric)} · {time(s)}
            </button>
          ))}
          <p>
            <a href="#copilot">{t("Local AI copilot", "المساعد المحلي")}</a> ·{" "}
            <a href="#world">{t("World panel", "الأسواق العالمية")}</a> ·{" "}
            <a href="#query">SQL</a>
          </p>
        </section>
      </div>
    </div>
  );
}
