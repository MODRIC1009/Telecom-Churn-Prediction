import { active10, record10 } from "../lib/case10";
import { useMemo, useState, useRef, useEffect } from "react";
import { Code, markets } from "../lib/catalog";
import { Country, download, num, pct, useT } from "./common";
import { Slider, Stats } from "./five";
import { brand, colors } from "../lib/engine7";
import {
  Move,
  Turn,
  setup95,
  issues95,
  advance95,
  field95,
  evaluate95,
  replay95,
  spend95,
  optimize95,
  quarters,
  paths,
} from "../lib/arena95";
import { ChevronRight, Download, Presentation, Undo2 } from "lucide-react";

export default function Arena({
  code,
  pick,
}: {
  code: Code;
  pick: (c: Code) => void;
}) {
  const t = useT();
  const restored = active10()?.arena;
  const [seed, seedSet] = useState(restored?.seed ?? 42),
    [entry, enter] = useState(restored?.entry ?? false),
    [move, plan] = useState<Move>(restored?.move ?? setup95),
    [turns, log] = useState<Turn[]>(restored?.turns ?? []),
    [note, write] = useState(restored?.note ?? ""),
    [slide, show] = useState(0);
  useEffect(
    () => record10("arena", { seed, entry, move, turns, note }, code),
    [seed, entry, move, turns, note, code],
  );
  const dialog = useRef<HTMLDialogElement>(null);
  const game = useMemo(
    () => ({ market: code, seed, entry }),
    [code, seed, entry],
  );
  const finished = turns.length === quarters;
  const history = useMemo(
    () => (finished ? turns.slice(0, -1) : turns),
    [finished, turns],
  );
  const field = useMemo(() => field95(game, history), [game, history]);
  const current = field[0][0],
    issues = issues95(current, move),
    ok = !issues.length;
  const advice = useMemo(
    () => optimize95(game, field, move),
    [
      game,
      field,
      move.risk,
      move.limit,
      move.ceiling,
      move.reserve,
      move.budget,
    ],
  );
  const result = useMemo(
    () => (ok ? evaluate95(game, field, move) : null),
    [game, field, move, ok],
  );
  const timeline = useMemo(() => replay95(game, turns), [game, turns]);
  const preview = ok ? advance95(game, current, move, 0) : null;
  const set = (k: keyof Move, n: number) => plan({ ...move, [k]: n });
  const label: Record<keyof Move, string> = {
    price: t("Monthly price", "السعر الشهري"),
    build: t("New capacity", "سعة جديدة"),
    contacts: t("Contacts", "اتصالات"),
    balance: t("Share for group A %", "حصة الفئة أ"),
    budget: t("Quarterly budget", "ميزانية الربع"),
    limit: t("Contact limit", "حد الاتصالات"),
    ceiling: t("Capacity ceiling", "سقف السعة"),
    reserve: t("Reserve %", "احتياطي"),
    risk: t("Downside weight %", "وزن المخاطر"),
  };
  const slider = (k: keyof Move, min: number, max: number, step: number) => (
    <Slider
      key={k}
      label={label[k]}
      min={min}
      max={max}
      step={step}
      v={move[k]}
      set={(n) => set(k, n)}
    />
  );
  const reasons: Record<string, string> = {
    budget: t(
      "Spend exceeds the available budget.",
      "الإنفاق يتجاوز الميزانية.",
    ),
    contacts: t(
      "Too many contacts for this limit.",
      "عدد الاتصالات يتجاوز الحد.",
    ),
    capacity: t("Planned capacity exceeds the ceiling.", "السعة تتجاوز السقف."),
    eligible: t(
      "Contacts exceed existing accounts. Enter the market before contacting anyone.",
      "عدد الاتصالات أكبر من الحسابات الحالية. ادخل السوق أولاً.",
    ),
  };
  const spend = spend95(current, move),
    available = move.budget * (1 - move.reserve / 100);
  const names = [
    t("Your strategy", "استراتيجيتك"),
    t("Hold steady", "دون تدخل"),
    t("Simple rule", "قاعدة بسيطة"),
  ];
  const sensitivity = ok
    ? [0.8, 1, 1.2].map((x) => advance95(game, current, move, 0, x).cash)
    : [];
  const q = current.q + 1;
  const scenario = finished ? turns : [...turns, { move, note }];
  const rows = finished
    ? timeline
    : preview
      ? [...timeline, preview]
      : timeline;
  const source =
    "https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/main/docs/V95.md";
  function undo() {
    if (!turns.length) return;
    const last = turns[turns.length - 1];
    plan(last.move);
    write(last.note);
    log(turns.slice(0, -1));
  }
  function reset() {
    log([]);
    plan(setup95);
    write("");
    seedSet(42);
    enter(false);
  }
  function commit() {
    if (!ok || finished) return;
    log(scenario);
    if (q < quarters) {
      write("");
      plan({
        ...move,
        build: 0,
        contacts: Math.min(preview!.counts[0], move.contacts),
      });
    }
  }
  function exportReport(json: boolean) {
    if (!preview || !result) return;
    const brief = (ar: boolean) => {
      const L = (en: string, arabic: string) => (ar ? arabic : en);
      return [
        "## " +
          L("Operator review", "مراجعة المشغل") +
          " · " +
          markets[code][ar ? 1 : 0],
        L(
          "Fictional units. The final row is ",
          "وحدات افتراضية. الصف الأخير ",
        ) +
          (finished ? L("committed", "معتمد") : L("a preview", "معاينة")) +
          " · " +
          L("Seed", "البذرة") +
          " " +
          seed +
          " · " +
          (entry
            ? L("Market entry", "دخول السوق")
            : L("Incumbent", "مشغل قائم")),
        L(
          "Quarter / price / investment slots / contacts / spend / subscribers / cash / discounted value",
          "الربع / السعر / السعة الجديدة / الاتصالات / الإنفاق / المشتركين / التدفق / القيمة المخصومة",
        ),
        ...rows.map(
          (x, i) =>
            [
              i + 1,
              scenario[i].move.price,
              scenario[i].move.build,
              x.calls[0] + x.calls[1],
              x.spend,
              x.counts[0],
              x.cash,
              num(x.state.value),
            ].join(" / ") +
            "\n\n    " +
            scenario[i].note.replace(/[\r\n]/g, " "),
        ),
        L(
          "Matched paths · mean / P10 / P90",
          "المسارات المتطابقة · المتوسط / المئين العاشر / التسعين",
        ),
        ...result.policies.map((x, i) =>
          [
            L(["Player", "Hold", "Rule"][i], ["اللاعب", "ثبات", "قاعدة"][i]),
            num(x.mean),
            num(x.low),
            num(x.high),
          ].join(" / "),
        ),
        L("Mean regret", "متوسط الندم") +
          " " +
          num(result.regret) +
          " · " +
          L("Contact gap", "فجوة الاتصال") +
          " " +
          (preview.gap === null ? "—" : pct(preview.gap)),
        L("Methods and sources", "المنهجية والمصادر") + " · " + source,
      ].join("\n\n");
    };
    const body = json
      ? JSON.stringify(
          {
            version: "9.5",
            game,
            turns: scenario,
            committed: turns.length,
            rows,
            result,
            sensitivity,
            source,
          },
          null,
          2,
        )
      : brief(false) + "\n\n---\n\n" + brief(true);
    download(
      "Arena-" + code + "-Q" + q + (json ? ".json" : ".md"),
      new Blob([body], {
        type: json ? "application/json" : "text/markdown;charset=utf-8",
      }),
    );
  }
  const slides = [
    t("Market position", "وضع السوق"),
    t("Downside and alternatives", "المخاطر والبدائل"),
    t("Quarterly decisions", "القرارات الفصلية"),
  ];
  function present() {
    if (ok) {
      show(0);
      dialog.current?.showModal();
    }
  }
  useEffect(() => {
    function command(e: Event) {
      const action = (e as CustomEvent).detail;
      if (action === "report") exportReport(false);
      if (action === "present") present();
      if (action === "undo") undo();
    }
    window.addEventListener("action95", command);
    return () => window.removeEventListener("action95", command);
  });
  const comparison = result && (
    <div className="scroll95">
      <table>
        <thead>
          <tr>
            {[
              t("Strategy", "الاستراتيجية"),
              t("Mean", "متوسط"),
              "P10",
              "P90",
              t("Loss chance", "احتمال الخسارة"),
            ].map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {result.policies.map((x, i) => (
            <tr key={i}>
              <td>{names[i]}</td>
              <td>{num(x.mean)}</td>
              <td>{num(x.low)}</td>
              <td>{num(x.high)}</td>
              <td>{pct(x.loss)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
  const ledger = (
    <div className="scroll95">
      <table>
        <thead>
          <tr>
            {[
              "Q",
              t("Price", "السعر"),
              t("Build", "إنشاء"),
              t("Contacts", "الاتصالات"),
              t("Spend", "الإنفاق"),
              "Tide",
              t("Cash", "تدفق"),
              t("Value", "القيمة"),
              t("Note", "ملاحظة"),
            ].map((x) => (
              <th key={x}>{x}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <td>
                {i + 1}
                {i === turns.length ? " *" : ""}
              </td>
              <td>{scenario[i].move.price}</td>
              <td>{scenario[i].move.build}</td>
              <td>{r.calls[0] + r.calls[1]}</td>
              <td>{num(r.spend)}</td>
              <td>{r.counts[0]}</td>
              <td>{num(r.cash)}</td>
              <td>{num(r.state.value)}</td>
              <td className="note95">{scenario[i].note}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
  const market = preview && (
    <div className="share95">
      {preview.counts.map((n, i) => (
        <div key={i}>
          <span>
            {brand[i]} · {n}
          </span>
          <i>
            <b style={{ width: pct(n / 3000), background: colors[i] }} />
          </i>
          <strong>{pct(n / 3000)}</strong>
          <small>
            {t("Price", "السعر")} {preview.state.prices[i]}
          </small>
        </div>
      ))}
    </div>
  );
  return (
    <div className="arena95">
      <div className="bar95">
        <fieldset disabled={turns.length > 0} className="bar95">
          <Country code={code} onChange={pick} />
          <select
            aria-label={t("Starting position", "المركز الأولي")}
            value={+entry}
            onChange={(e) => {
              const next = !!+e.target.value;
              enter(next);
              plan({
                ...move,
                contacts: next ? 0 : 120,
                build: 100,
                ceiling: Math.max(1100, move.ceiling),
              });
            }}
          >
            <option value={0}>{t("Incumbent", "مشغل قائم")}</option>
            <option value={1}>{t("Market entry", "دخول السوق")}</option>
          </select>
          <label>
            {t("Seed", "البذرة")}{" "}
            <input
              type="number"
              min={1}
              max={9999}
              value={seed}
              onChange={(e) =>
                seedSet(
                  Math.min(9999, Math.max(1, Math.floor(+e.target.value))),
                )
              }
            />
          </label>
        </fieldset>
        <button disabled={!turns.length} onClick={undo}>
          <Undo2 size={15} />
          {t("Undo quarter", "تراجع عن الربع")}
        </button>
        <button onClick={reset}>{t("Reset game", "إعادة اللعبة")}</button>
        <a
          target="_blank"
          rel="noreferrer"
          href={"#workspace?market=" + code + "&view=arena"}
        >
          {t("Open Studio", "فتح الاستوديو")} ↗
        </a>
      </div>
      <div className="board95">
        <div className="hero95">
          <div className="bar95">
            <small>GULFSIGNAL / CEO ARENA</small>
            <b>
              {code} · Q{q} / 8 ·{" "}
              {finished ? t("Complete", "مكتمل") : t("Preview", "معاينة")}
            </b>
          </div>
          <div className="ticks95">
            {Array.from({ length: 8 }, (_, i) => (
              <i
                key={i}
                data-status={
                  i < turns.length
                    ? "done"
                    : i === turns.length
                      ? "active"
                      : "pending"
                }
              />
            ))}
          </div>
          <h2>{t("Lead Tide for eight quarters", "قد تايد لثمانية أرباع")}</h2>
          <p>
            {t(
              "Three fictional operators · 3,000 accounts · simulated units",
              "ثلاثة مشغلين افتراضيين · ٣٠٠٠ حساب · وحدات محاكاة",
            )}
          </p>
          {preview ? (
            <>
              <div className="value95" aria-live="polite">
                <small>
                  {t(
                    "Cumulative discounted value",
                    "القيمة المخصومة التراكمية",
                  )}
                </small>
                <strong dir="ltr">{num(preview.state.value)}</strong>
              </div>
              {market}
              <p>
                {t("Joined", "انضم")} +{preview.incoming}　{t("Left", "غادر")} −
                {preview.left}　{t("Blocked", "محجوب")} {preview.blocked}
              </p>
            </>
          ) : (
            <div role="alert">
              {issues.map((k) => (
                <p key={k}>{reasons[k]}</p>
              ))}
            </div>
          )}
        </div>
        <section className="card decision95">
          <h3>
            {t("Quarter plan", "خطة الربع")} · Q{q}
          </h3>
          <fieldset disabled={finished}>
            <div className="pair95">
              {slider("price", 26, 50, 1)}
              {slider("build", 0, 500, 25)}
              {slider("contacts", 0, 600, 1)}
              {slider("balance", 0, 100, 5)}
            </div>
            <details>
              <summary>{t("Limits and risk", "الحدود والمخاطر")}</summary>
              <div className="pair95">
                {slider("budget", 0, 20000, 250)}
                {slider("limit", 0, 600, 10)}
                {!turns.length ? (
                  slider("ceiling", entry ? 0 : 1100, 3000, 100)
                ) : (
                  <span>
                    {label.ceiling} · {move.ceiling}
                  </span>
                )}
                {slider("reserve", 0, 80, 5)}
                {slider("risk", 0, 100, 5)}
              </div>
            </details>
            <p>
              {t("Spend / available", "الإنفاق / المتاح")}{" "}
              <b dir="ltr">
                {num(spend)} / {num(available)}
              </b>
            </p>
            <input
              className="input95"
              maxLength={120}
              aria-label={t("Quarter note", "ملاحظة الربع")}
              placeholder={t("Why this decision?", "سبب القرار")}
              value={note}
              onChange={(e) => write(e.target.value)}
            />
            <div className="bar95">
              <button className="go95" disabled={!ok} onClick={commit}>
                {t("Commit quarter", "اعتماد الربع")} <ChevronRight size={16} />
              </button>
              <button
                disabled={!advice.length}
                onClick={() => plan(advice[0].move)}
              >
                {t("Apply best grid plan", "تطبيق أفضل خطة")}
              </button>
            </div>
          </fieldset>
          <small>
            {finished
              ? t(
                  "Eight quarters recorded. Undo to revise the last one.",
                  "تم تسجيل ثمانية أرباع. تراجع لتعديل الأخير.",
                )
              : advice.length
                ? t("Feasible grid plans", "خطط متاحة") +
                  " " +
                  advice.length +
                  " · " +
                  t(
                    "Best risk-adjusted quarter value",
                    "أفضل قيمة ربع سنوية معدلة بالمخاطر",
                  ) +
                  " " +
                  num(advice[0].score) +
                  " · " +
                  label.price +
                  " " +
                  advice[0].move.price +
                  " · " +
                  label.build +
                  " " +
                  advice[0].move.build +
                  " · " +
                  label.contacts +
                  " " +
                  advice[0].move.contacts
                : t("No feasible grid plan", "لا توجد خطة ممكنة")}
          </small>
        </section>
      </div>
      {preview && result && (
        <>
          <Stats
            values={[
              [t("Quarter cash", "تدفق الربع"), num(preview.cash)],
              [
                t("Capacity used", "السعة المستخدمة"),
                preview.counts[0] + " / " + preview.state.capacity,
              ],
              [
                t("12-quarter CLV", "قيمة ١٢ ربعاً"),
                preview.clv === null ? "—" : num(preview.clv),
              ],
              [
                t("Contact rate gap", "فجوة معدل الاتصال"),
                preview.gap === null ? "—" : pct(preview.gap),
              ],
            ]}
          />
          <section className="card">
            <h3>
              {t("Matched scenarios", "سيناريوهات متطابقة")} · {paths}
            </h3>
            {comparison}
            <p>
              {t(
                "Mean regret against the best of these three strategies per path",
                "متوسط الندم مقارنة بأفضل استراتيجية لكل مسار",
              )}{" "}
              · {num(result.regret)}
            </p>
            <p>
              {t(
                "Quarter cash at 80%, 100% and 120% price sensitivity",
                "تدفق الربع عند حساسية سعر ٨٠٪ و١٠٠٪ و١٢٠٪",
              )}{" "}
              · <bdi>{sensitivity.map(num).join(" / ")}</bdi>
            </p>
            <small>
              {t(
                "Contact rates by simulated preference group",
                "معدلات الاتصال حسب فئة التفضيلات الافتراضية",
              )}{" "}
              · A {preview.rates[0] === null ? "—" : pct(preview.rates[0])} · B{" "}
              {preview.rates[1] === null ? "—" : pct(preview.rates[1])}
            </small>
          </section>
          <section className="card">
            <div className="bar95">
              <h3>{t("Decision history", "سجل القرارات")}</h3>
              <button onClick={present}>
                <Presentation size={15} />
                {t("Briefing", "العرض")}
              </button>
              <button onClick={() => exportReport(false)}>
                <Download size={15} />
                {t("Bilingual report", "تقرير ثنائي اللغة")}
              </button>
              <button onClick={() => exportReport(true)}>JSON</button>
            </div>
            {ledger}
            <small>
              {t(
                "* Preview. Export before leaving. Guided journeys keep decisions in this tab.",
                "* معاينة. صدّر قبل المغادرة. تعاد اللعبة عند الانتقال.",
              )}
            </small>
          </section>
        </>
      )}
      <details className="card">
        <summary>{t("Rules and evidence", "القواعد والأدلة")}</summary>
        <p>
          {t(
            "Capacity costs 18 per new slot. Entry costs 2,600. Contacts cost 6 and alter switching only through assumed responses. No real customer recommendations. Synthetic A and B differ in price sensitivity. The contact gap is descriptive.",
            "السعة تكلف ١٨ لكل وحدة. الدخول ٢٦٠٠ والاتصال ٦. الاستجابة افتراضية ولا توجد توصيات حقيقية. الفئتان مختلفتان في حساسية السعر.",
          )}
        </p>
        <p>
          {t(
            "Grid search blends mean and tenth-percentile quarterly gain. Baselines hold price at 38. The simple rule adds capacity near saturation and contacts up to 10%. Secondary paths cap contacts at available accounts. Risk estimates describe these simulations only.",
            "يمزج البحث بين المتوسط والمئين العاشر. السعر المرجعي ٣٨. تضيف القاعدة سعة عند الازدحام وتتصل بنحو ١٠٪. تقديرات المخاطر للمحاكاة فقط.",
          )}
        </p>
        <a href={source} target="_blank" rel="noreferrer">
          {t("Study assumptions and sources", "افتراضات الدراسة والمصادر")} ↗
        </a>
      </details>
      <dialog
        ref={dialog}
        className="deck95"
        aria-label={t("Quarter briefing", "عرض الربع")}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight") show(Math.min(2, slide + 1));
          if (e.key === "ArrowLeft") show(Math.max(0, slide - 1));
        }}
      >
        <div className="bar95">
          <button onClick={() => dialog.current?.close()}>
            {t("Close", "إغلاق")}
          </button>
          <button disabled={slide === 0} onClick={() => show(slide - 1)}>
            {t("Previous", "السابق")}
          </button>
          <button disabled={slide === 2} onClick={() => show(slide + 1)}>
            {t("Next", "التالي")}
          </button>
        </div>
        <h2 aria-live="polite">
          {slides[slide]} · {code} · Q{q} · {slide + 1}/3
        </h2>
        {slide === 0 ? market : slide === 1 ? comparison : ledger}
      </dialog>
    </div>
  );
}
