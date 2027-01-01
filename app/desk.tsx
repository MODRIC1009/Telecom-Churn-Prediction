"use client";
import { useState, useMemo } from "react";
import { useT, download, pct, num, compact } from "./common";
import { Code } from "../lib/catalog";
import { simulate, policy, experiment } from "../lib/simulation";
import { Reliability, Impact, Embedding } from "./evidence";
import { Engineering } from "./engineering";
import { RiskCurves } from "./charts";
import { Inspector } from "./inspector";
import study from "../lib/frontier.json";

import Papa from "papaparse";
import { Brief, Profile, Trust } from "./workspace";
export default function Desk({
  id,
  code,
  pick,
}: {
  id: string;
  code: Code;
  pick: (c: Code) => void;
}) {
  return (
    <div className="studio3">
      {id === "frontier" ? (
        <>
          <Arena />
          <RiskCurves />
          <Reliability />
        </>
      ) : id === "segments" ? (
        <>
          <Segments />
          <Embedding />
        </>
      ) : id === "twin" ? (
        <>
          <Twin />
          <Impact />
        </>
      ) : id === "trust" ? (
        <>
          <Engineering />
          <Trust />
        </>
      ) : id === "profile" ? (
        <Profile />
      ) : (
        <Brief code={code} pick={pick} />
      )}
    </div>
  );
}
function Arena() {
  const t = useT(),
    [cut, set] = useState(50),
    [loss, cost] = useState(5),
    [sort, order] = useState("ap");
  const rows = study.table
    .map(({ bins, events, ...r }) => {
      const s = policy(bins, events, cut);
      return { ...r, ...s, penalty: s.fp + s.fn * loss };
    })
    .sort((a, b) =>
      sort === "penalty"
        ? a.penalty - b.penalty
        : sort === "auc"
          ? b.auc - a.auc
          : b.ap - a.ap,
    );
  const fmt = (a: number[]) => a.map((v) => v.toFixed(3)).join(" … ");
  return (
    <>
      <p className="tag3">
        {t("Held out · Non-GCC sample", "عينة اختبار خارج الخليج")} ·{" "}
        {num(study.n)} / {num(study.profiles)} {t("profiles", "ملف")}
      </p>
      <section>
        <h3>{t("Which mistakes matter most?", "ما الأخطاء الأكثر تكلفة؟")}</h3>
        <p>
          {t(
            "All models share five outer folds. Identical feature profiles stay together. Billing and contract exclusions test which data matters.",
            "خمسة أجزاء للاختبار مع تجميع الملفات المتطابقة. نقيس أثر استبعاد الفواتير أو نوع العقد.",
          )}
        </p>
        <div className="grid">
          <label>
            {t("Alert threshold", "عتبة التنبيه")} · {cut}%
            <input
              type="range"
              min="1"
              max="99"
              value={cut}
              onChange={(e) => set(+e.target.value)}
            />
          </label>
          <label>
            {t("Miss cost / false alarm", "نسبة تكلفة الإغفال")} · {loss}×
            <input
              type="range"
              min="1"
              max="30"
              value={loss}
              onChange={(e) => cost(+e.target.value)}
            />
          </label>
          <label>
            {t("Rank by", "الترتيب")}
            <select value={sort} onChange={(e) => order(e.target.value)}>
              <option value="ap">
                {t("Average precision", "متوسط الدقة")}
              </option>
              <option value="auc">ROC AUC</option>
              <option value="penalty">
                {t("Weighted errors", "تكلفة الأخطاء")}
              </option>
            </select>
          </label>
        </div>
        <div className="scroll3">
          <table>
            <thead>
              <tr>
                {[
                  t("Model", "النموذج"),
                  "AP",
                  "ROC AUC",
                  t("95% CI", "فاصل الثقة ٩٥٪"),
                  "Δ AUC vs logistic · 95%",
                  "Brier",
                  t("Log loss", "الخسارة اللوغاريتمية"),
                  t("Precision", "الدقة"),
                  t("Recall", "الاستدعاء"),
                  "F1",
                  "TP",
                  "FP",
                  "FN",
                  "TN",
                  t("Cost", "التكلفة"),
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name}>
                  <td>
                    <b>{r.name}</b>
                  </td>
                  {[
                    r.ap.toFixed(3),
                    r.auc.toFixed(3),
                    fmt(r.ci),
                    fmt(r.delta),
                    r.brier.toFixed(3),
                    r.loss.toFixed(3),
                    pct(r.precision),
                    pct(r.recall),
                    pct(r.f1),
                    r.tp,
                    r.fp,
                    r.fn,
                    r.tn,
                    num(r.penalty),
                  ].map((v, i) => (
                    <td key={i}>{v}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          {t(
            "Paired bootstrap over profiles, 300 draws. Intervals condition on fitted models. A difference spanning zero is inconclusive. Costs are relative units.",
            "٣٠٠ عينة إعادة سحب للملفات. الفرق الذي يشمل الصفر غير حاسم. التكلفة بوحدات نسبية.",
          )}
        </p>
        <button
          onClick={() =>
            download(
              "model-audit.csv",
              Papa.unparse(
                rows.map((r) => ({
                  ...r,
                  ci: fmt(r.ci),
                  delta: fmt(r.delta),
                  cut,
                  loss,
                })),
              ),
            )
          }
        >
          {t("Export comparison", "تصدير المقارنة")}
        </button>
      </section>
      <section>
        <h3>
          {t("Reliability · leading model", "معايرة النموذج المتصدر")} ·{" "}
          {rows[0].name}
        </h3>
        <p>
          {t(
            "Observed churn by predicted risk band. Compare each bar with its labeled range.",
            "نسبة المغادرة الفعلية حسب فئة الاحتمال.",
          )}
        </p>
        {Array.from({ length: 10 }, (_, i) => {
          const m = study.table.find((m) => m.name === rows[0].name)!;
          const count = (v: number[]) =>
            v.slice(i * 10, i * 10 + 10).reduce((s, n) => s + n, 0);
          const n = count(m.bins),
            p = count(m.events) / n;
          return n ? (
            <div key={i} className="stack3">
              <span>
                {i * 10}–{i * 10 + 10}%
              </span>
              <div className="track3" style={{ flex: 1 }}>
                <div style={{ width: pct(p) }} />
              </div>
              <small>{n}</small>
              <b>{pct(p)}</b>
            </div>
          ) : null;
        })}
        <p>
          {t(
            "The live predictor uses its original transparent logistic model. This comparison is a separate experiment.",
            "يستخدم التنبؤ المباشر الانحدار اللوجستي الأصلي. المقارنة تجربة منفصلة.",
          )}
        </p>
        <a href="#research">
          {t("Inspect the deployed model", "تفاصيل النموذج")}
        </a>
      </section>
      <Inspector />
    </>
  );
}
function Segments() {
  const t = useT(),
    [i, set] = useState(0),
    [angle, rotate] = useState(0.6),
    [id, choose] = useState(0),
    m = study.segments[i],
    g = m.groups.find((g) => g.id === id) ?? m.groups[0];
  return (
    <>
      <div className="toolbar">
        {study.segments.map((s, j) => (
          <button
            key={s.name}
            aria-pressed={j === i}
            onClick={() => {
              set(j);
              choose(0);
            }}
          >
            {s.name}
          </button>
        ))}
      </div>
      <div className="grid two">
        <section>
          <h3>{t("Profile centroids · PCA", "مراكز المجموعات")}</h3>
          <svg viewBox="0 0 460 310" className="visual" direction="ltr">
            <rect width="460" height="310" rx="18" fill="#071934" />
            {Array.from({ length: 11 }, (_, k) => (
              <path
                key={k}
                d={
                  "M 20 " +
                  (110 + k * 15) +
                  " L440 " +
                  (110 + k * 15) +
                  " M " +
                  (125 + k * 21) +
                  " 110 L " +
                  (20 + k * 42) +
                  " 260"
                }
                stroke="#275072"
                fill="none"
              />
            ))}
            {m.groups.map((o) => {
              const [x, y, z] = o.point,
                a = x * Math.cos(angle) - z * Math.sin(angle),
                b = z * Math.cos(angle) + x * Math.sin(angle),
                r = 9 + Math.sqrt(o.n) * 0.4;
              return (
                <g
                  key={o.id}
                  transform={
                    "translate(" +
                    Math.max(36, Math.min(424, 230 + 76 * a)) +
                    " " +
                    Math.max(35, Math.min(275, 150 + 25 * b - 65 * y)) +
                    ")"
                  }
                  onClick={() => choose(o.id)}
                  style={{ cursor: "pointer" }}
                >
                  <circle
                    r={r}
                    fill={o.id === g.id ? "#58ebcf" : "#538ceb"}
                    stroke="white"
                  />
                  <text
                    y={4}
                    textAnchor="middle"
                    fontSize={12}
                    fontWeight={800}
                  >
                    {o.id < 0 ? "N" : o.id + 1}
                  </text>
                </g>
              );
            })}
          </svg>
          <label>
            {t("Rotate projection", "تدوير")}
            <input
              type="range"
              min={0}
              max={6.28}
              step={0.01}
              value={angle}
              onChange={(e) => rotate(+e.target.value)}
            />
          </label>
          <p>
            {t("Three components explain", "ثلاثة مكونات تفسر")}{" "}
            {pct(study.variance.reduce((a, b) => a + b))} · Silhouette{" "}
            {m.silhouette?.toFixed(3) ?? "—"} · {t("Noise", "ضوضاء")} {m.noise}
          </p>
        </section>
        <section>
          <small className="tag3">
            {t("Descriptive · sample only", "وصفي · عينة")}
          </small>
          <h2>
            {num(g.n)} {t("customers", "عميل")}
          </h2>
          {[
            [t("Churn", "المغادرة"), pct(g.rate)],
            [t("Mean tenure (months)", "متوسط الأشهر"), num(g.months)],
            [t("Monthly charge", "الرسوم الشهرية"), num(g.charge)],
          ].map(([k, v]) => (
            <div key={k} className="stack3">
              {k}
              <b>{v}</b>
            </div>
          ))}
          <div className="toolbar">
            {m.groups.map((o) => (
              <button
                key={o.id}
                aria-pressed={o.id === g.id}
                onClick={() => choose(o.id)}
              >
                {o.id < 0 ? "Noise" : o.id + 1}
              </button>
            ))}
          </div>
          <p>
            {t(
              "Clustered on ten inputs without churn. Sizes under 15 are suppressed. Labels are local to each run. Bubble area approximates size. Noise is excluded from silhouette.",
              "التجميع بعشر خصائص دون المغادرة. نخفي المجموعات دون ١٥. الترقيم خاص بكل خوارزمية.",
            )}
          </p>
        </section>
      </div>
    </>
  );
}
function Twin() {
  const t = useT(),
    defaults = [4, 1, 90, 20, 100000, 24, 1],
    [v, change] = useState(() => {
      const a = new URLSearchParams(location.hash.split("?")[1])
        .get("s")
        ?.split(",")
        .map(Number);
      return a?.length === 7 &&
        a.every(
          (x, i) =>
            Number.isFinite(x) &&
            x >= [0, -3, 0, 1, 0, 3, 0][i] &&
            x <= [20, 10, 500, 200, 1000000, 60, 6][i],
        ) &&
        Number.isInteger(a[5])
        ? a
        : defaults;
    }),
    [shared, share] = useState(""),
    [history, record] = useState<number[][]>([]),
    [redo, stash] = useState<number[][]>([]),
    [h, l, m, c, b, n, u] = v;
  const r = useMemo(() => simulate(h, l, m, c, b, n, u), [h, l, m, c, b, n, u]),
    data = useMemo(experiment, []);
  const range = [
      Math.min(0, ...r.bands.map((a) => a.low)),
      Math.max(1, ...r.bands.map((a) => a.high)),
    ],
    y = (k: number) => 200 - ((k - range[0]) * 180) / (range[1] - range[0]),
    line = (key: "low" | "mid" | "high") =>
      r.bands.map((a, i) => [15 + (i * 570) / (n - 1), y(a[key])].join(","));
  return (
    <>
      <p className="tag3">
        {t("Simulated · 2,000 scenarios", "محاكاة · ٢٠٠٠ سيناريو")}
      </p>
      <div className="grid two">
        <section>
          <h3>{t("Subscriber lifecycle", "دورة حياة المشترك")}</h3>
          <div className="toolbar">
            <button
              onClick={() => {
                const url =
                  location.origin +
                  location.pathname +
                  "#twin?s=" +
                  v.join(",");
                share(url);
                navigator.clipboard?.writeText(url).catch(() => {});
              }}
            >
              {t("Share scenario", "مشاركة السيناريو")}
            </button>
            {shared && (
              <input
                aria-label="Scenario URL"
                readOnly
                value={shared.split("?")[0] + "?s=" + v.join(",")}
                onFocus={(e) => e.target.select()}
              />
            )}
          </div>
          {[
            t("Monthly churn %", "المغادرة الشهرية ٪"),
            t("Monthly reduction (points)", "انخفاض شهري بالنقاط"),
            t("Monthly margin · AED", "الهامش الشهري"),
            t("Contact cost · AED", "تكلفة الاتصال"),
            t("Budget · AED", "الميزانية"),
            t("Months", "الأشهر"),
            t("Shock scale (points)", "حجم التغير"),
          ].map((k, i) => (
            <label style={{ display: "block", marginTop: 12 }} key={i}>
              {k} · <b>{num(v[i])}</b>
              <input
                type="range"
                min={[0, -3, 0, 1, 0, 3, 0][i]}
                max={[20, 10, 500, 200, 1000000, 60, 6][i]}
                step={[0.1, 0.1, 1, 1, 1000, 1, 0.1][i]}
                value={v[i]}
                onChange={(e) => {
                  stash([]);
                  record([...history.slice(-25), v]);
                  change(v.map((a, j) => (j === i ? +e.target.value : a)));
                }}
              />
            </label>
          ))}
          <div className="toolbar">
            <button
              disabled={!history.length}
              onClick={() => {
                stash([...redo, v]);
                change(history.at(-1)!);
                record(history.slice(0, -1));
              }}
            >
              {t("Undo", "تراجع")}
            </button>
            <button
              disabled={!redo.length}
              onClick={() => {
                record([...history, v]);
                change(redo.at(-1)!);
                stash(redo.slice(0, -1));
              }}
            >
              {t("Redo", "إعادة الخطوة")}
            </button>
            <button
              onClick={() => {
                stash([]);
                record([...history, v]);
                change(defaults);
              }}
            >
              {t("Reset", "إعادة")}
            </button>
          </div>
        </section>
        <section>
          <small>{t("Median incremental profit", "وسيط الربح الإضافي")}</small>
          <h2>AED {num(r.last.mid)}</h2>
          <svg viewBox="0 0 600 230" className="visual">
            <polygon
              points={[...line("high"), ...line("low").reverse()].join(" ")}
              fill="#1ab2ab40"
            />
            <path
              d={"M15 " + y(0) + "h570"}
              stroke="#9eaabd"
              strokeDasharray="5 4"
            />
            <polyline
              points={line("mid").join(" ")}
              stroke="#1897a4"
              strokeWidth={4}
              fill="none"
            />
            <text y="223" x="16" fill="currentColor">
              1
            </text>
            <text y="223" x="560" fill="currentColor">
              {n}
            </text>
          </svg>
          <div className="stack3">
            P05 – P95{" "}
            <b>
              {compact(r.last.low)} … {compact(r.last.high)}
            </b>
          </div>
          <div className="stack3">
            {t("Loss frequency", "تكرار الخسارة")}
            <b>{pct(r.last.loss)}</b>
          </div>
          <div className="stack3">
            {t("Contacts", "الاتصالات")}
            <b>{num(r.people)}</b>
          </div>
          <p>
            {t(
              "One upfront contact per subscriber, up to 50,000. Constant monthly hazards within each draw, 8% annual discount. Independent shocks sum three centred uniform draws. The band shows simulated outcomes, not measured treatment effects.",
              "اتصال واحد بحد أقصى ٥٠ ألف وخصم سنوي ٨٪. النتائج محاكاة وليست أثراً مقاساً.",
            )}
          </p>
          <button
            onClick={() =>
              download(
                "simulation.csv",
                Papa.unparse(
                  r.bands.map((a) => ({
                    ...a,
                    hazard: h,
                    lift: l,
                    margin: m,
                    cost: c,
                    budget: b,
                    shock: u,
                  })),
                ),
              )
            }
          >
            {t("Export paths", "تصدير النتائج")}
          </button>
        </section>
      </div>
      <section>
        <h3>{t("Risk or uplift?", "الخطر أم الأثر؟")}</h3>
        <p>
          {t(
            "Synthetic randomised trial. Six response groups learned on 6,000 cases and evaluated on a separate 6,000. Cumulative incremental saves estimated with inverse assignment probabilities. The random policy uses the overall treatment effect.",
            "تجربة عشوائية اصطناعية. تدريب على ٦٠٠٠ وتقييم على ٦٠٠٠ منفصلة. العمود الأخير للاستهداف العشوائي.",
          )}
        </p>
        <small>
          Qini ·{" "}
          {num(data.reduce((a, d) => a + (d.target - d.uniform) / 10, 0))}{" "}
          {t(
            "additional saves averaged across targeting fractions",
            "متوسط الإنقاذ الإضافي",
          )}{" "}
          ·{" "}
          {t(
            "Blue = uplift, amber = risk, grey = random",
            "الأزرق للأثر والبرتقالي للخطر والرمادي للعشوائي",
          )}
        </small>
        <svg
          viewBox="0 0 620 225"
          className="visual"
          aria-label="Uplift comparison"
        >
          {(["target", "risk", "uniform"] as const).map((key, i) => {
            const vals = data.flatMap((d) => [d.target, d.risk, d.uniform]),
              min = Math.min(...vals),
              max = Math.max(...vals);
            return (
              <polyline
                key={key}
                fill="none"
                stroke={["#3178ef", "#df8a15", "#8494a7"][i]}
                strokeDasharray={i === 2 ? "5 4" : undefined}
                strokeWidth="3"
                points={data
                  .map((d, j) =>
                    [
                      20 + j * 58,
                      190 - (175 * (d[key] - min)) / (max - min),
                    ].join(","),
                  )
                  .join(" ")}
              />
            );
          })}
          <text fill="currentColor" x="20" y="219">
            0%
          </text>
          <text fill="currentColor" x="568" y="219">
            100%
          </text>
        </svg>
        <div className="scroll3">
          <table>
            <thead>
              <tr>
                <th>%</th>
                <th>{t("Uplift", "الأثر")}</th>
                <th>{t("Risk", "الخطر")}</th>
                <th>{t("Random", "عشوائي")}</th>
              </tr>
            </thead>
            <tbody>
              {data.map((a) => (
                <tr key={a.share}>
                  <td>{a.share}%</td>
                  <td>{a.target}</td>
                  <td>{a.risk}</td>
                  <td>{num(a.uniform)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
