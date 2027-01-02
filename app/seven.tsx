import dynamic from "next/dynamic";
import { useEffect, useState, useMemo, useRef } from "react";
import { Code, codes, markets } from "../lib/catalog";
import { Country, compact, num, pct, download, useT } from "./common";
import { Slider, Stats } from "./five";
import { economy, graph, replay, colors, brand } from "../lib/engine7";
import data from "../lib/world7.json";
import prices from "../lib/prices7.json";
import geo from "../lib/geo6.json";
import sites from "../lib/siting7.json";
import results from "../lib/advanced7.json";
import transfer from "../lib/transfer.json";
const Globe = dynamic(() => import("./globe7"), { ssr: false });
const Database = dynamic(() => import("./database7"), { ssr: false });
type Props = { code: Code; pick: (v: Code) => void };
function Table({ h, r }: { h: string[]; r: (string | number)[][] }) {
  return (
    <div className="sheet5">
      <table>
        <thead>
          <tr>
            {h.map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {r.map((a, i) => (
            <tr key={i}>
              {a.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function Chart({ series, labels }: { series: number[][]; labels: string[] }) {
  const max = Math.max(...series.flat()),
    min = Math.min(...series.flat());
  return (
    <div className="plot7">
      <svg
        viewBox="0 0 670 235"
        role="img"
        aria-label={labels.join(", ")}
        direction="ltr"
      >
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i}>
            <path
              d={"M68 " + (18 + i * 48) + "H652"}
              stroke="#7394ae"
              opacity=".22"
            />
            <text
              x="60"
              textAnchor="end"
              y={23 + i * 48}
              fontSize="13"
              fill="currentColor"
            >
              {num(max - (i * (max - min)) / 4)}
            </text>
          </g>
        ))}
        {series.map((a, j) => (
          <polyline
            key={j}
            points={a
              .map((v, i) =>
                [
                  68 + (i * 584) / Math.max(a.length - 1, 1),
                  210 - (192 * (v - min)) / (max - min || 1),
                ].join(","),
              )
              .join(" ")}
            fill="none"
            stroke={colors[j]}
            strokeLinejoin="round"
            strokeWidth="3.4"
          />
        ))}
      </svg>
      <div className="flex5">
        {labels.map((l, i) => (
          <b key={l}>
            <span style={{ color: colors[i] }}>● </span>
            {l}
          </b>
        ))}
      </div>
    </div>
  );
}
function Controls({
  spec,
  v,
  set,
}: {
  spec: [string, number, number][];
  v: number[];
  set: (v: number[]) => void;
}) {
  return (
    <div className="flex5">
      {spec.map(([label, min, max], i) => (
        <Slider
          key={label}
          label={label}
          min={min}
          max={max}
          v={v[i]}
          set={(a) => set(v.map((x, j) => (j === i ? a : x)))}
        />
      ))}
    </div>
  );
}
function Save({ name, value }: { name: string; value: unknown }) {
  const t = useT();
  return (
    <button
      onClick={() =>
        download(
          name + ".json",
          new Blob([JSON.stringify(value, null, 2)], {
            type: "application/json",
          }),
        )
      }
    >
      {t("Export run", "تصدير النتائج")} ↓
    </button>
  );
}
function universeParam(k: string, fallback: number, min: number, max: number) {
  const p = new URLSearchParams(location.hash.split("?")[1]);
  const x = Number(p.get(k));
  return p.has(k) && Number.isInteger(x) && x >= min && x <= max ? x : fallback;
}
const defaults = [20, 7, 4, 3, 12, 42, 1];
function Economy({ code, pick }: Props) {
  const t = useT(),
    [v, change] = useState(() =>
      defaults.map((x, i) =>
        i === 0
          ? universeParam("discount", x, 0, 40)
          : i === 5
            ? universeParam("seed", x, 1, 99)
            : x,
      ),
    ),
    [month, date] = useState(() => universeParam("month", 60, 0, 60)),
    [key, metric] = useState<"share" | "profit" | "quality" | "price">("share"),
    [playing, play] = useState(false),
    [past, back] = useState<number[][]>([]),
    [future, next] = useState<number[][]>([]);
  const set = (a: number[]) => {
    back([...past, v].slice(-30));
    next([]);
    change(a);
  };
  const result = useMemo(() => economy(code, v), [code, v]),
    base = useMemo(() => economy(code, [0, ...v.slice(1)]), [code, v]);
  const now = result[month],
    leader = now.slice().sort((a, b) => b.n - a.n)[0];
  useEffect(() => {
    if (playing) {
      const i = setInterval(() => date((m) => (m === 60 ? 0 : m + 1)), 300);
      return () => clearInterval(i);
    }
  }, [playing]);
  const [saved, remember] = useState<number[]>();
  useEffect(() => {
    try {
      const a = JSON.parse(localStorage.getItem("economy7") || "null");
      if (Array.isArray(a) && a.length === 7 && a.every(Number.isFinite))
        remember(a);
    } catch {}
  }, []);
  const specs: [string, number, number][] = [
    [t("Tide price cut %", "خصم تايد"), 0, 40],
    [t("Investment", "استثمار"), 0, 15],
    [t("Marketing", "التسويق"), 0, 15],
    [t("Retention", "الاستبقاء"), 0, 10],
    [t("Launch month · 0 off", "شهر الإطلاق"), 0, 60],
    [t("Seed", "البذرة"), 1, 99],
  ];
  return (
    <>
      <section className="card">
        <span className="pill5">
          {t(
            "3 fictional carriers · 3,000 accounts",
            "٣ مشغلين افتراضيين · ٣٠٠٠ حساب",
          )}
        </span>
        <h2>{t("Run a five-year price war", "محاكاة المنافسة لخمس سنوات")}</h2>
        <div className="flex5">
          <Country code={code} onChange={pick} />
          <a
            href={
              "#universe?market=" +
              code +
              "&seed=" +
              v[5] +
              "&discount=" +
              v[0] +
              "&month=" +
              month
            }
          >
            {t("Simulate network demand", "محاكاة طلب الشبكة")} ↗
          </a>
          <button
            aria-pressed={!!v[6]}
            onClick={() => set([...v.slice(0, 6), 1 - v[6]])}
          >
            {v[6]
              ? t("Adaptive rivals", "استجابة ديناميكية")
              : t("Fixed rivals", "مشغلون ثابتون")}
          </button>
          <button
            disabled={!past.length}
            onClick={() => {
              next([v, ...future]);
              change(past.at(-1)!);
              back(past.slice(0, -1));
            }}
          >
            {t("Undo", "تراجع")}
          </button>
          <button
            disabled={!future.length}
            onClick={() => {
              back([...past, v]);
              change(future[0]);
              next(future.slice(1));
            }}
          >
            {t("Redo", "إعادة")}
          </button>
          <button
            onClick={() => {
              remember(v);
              try {
                localStorage.setItem("economy7", JSON.stringify(v));
              } catch {}
            }}
          >
            {t("Save settings", "حفظ")}
          </button>
          {saved && (
            <button onClick={() => set(saved)}>
              {t("Restore", "استعادة")}
            </button>
          )}
        </div>
        <Controls spec={specs} v={v} set={set} />
        <Stats
          values={[
            [t("Share leader", "الأعلى حصة"), leader.name],
            [t("Tide accounts", "حسابات تايد"), num(now[0].n)],
            [
              t("Tide profit Δ", "فرق الربح"),
              compact(now[0].profit - base[month][0].profit),
            ],
            [
              t("Switches", "انتقالات"),
              now.flatMap((a) => a.moves).reduce((a, b) => a + b, 0),
            ],
          ]}
        />
        <div className="flex5">
          {(["share", "profit", "quality", "price"] as const).map((k, i) => (
            <button key={k} aria-pressed={key === k} onClick={() => metric(k)}>
              {t(
                ["Share %", "Profit · k", "Quality %", "Price"][i],
                ["الحصة", "الربح", "الجودة", "السعر"][i],
              )}
            </button>
          ))}
        </div>
        <Chart
          labels={brand}
          series={brand.map((_, i) =>
            result
              .slice(0, month + 1)
              .map(
                (r) =>
                  r[i][key] *
                  (key === "profit" ? 0.001 : key === "price" ? 1 : 100),
              ),
          )}
        />
        <div className="flex5">
          <button onClick={() => play(!playing)}>
            {playing ? t("Pause", "توقف") : t("Replay", "تشغيل")}
          </button>
          <Slider
            label={t("Month", "الشهر")}
            min={0}
            max={60}
            v={month}
            set={date}
          />
        </div>
        <Table
          h={[
            "Operator",
            "Accounts",
            "Price",
            "Share",
            "Churn",
            "Revenue",
            "Cumulative profit",
            "Quality",
          ]}
          r={now.map((a) => [
            a.name,
            a.n,
            num(a.price),
            pct(a.share),
            pct(a.churn),
            num(a.revenue),
            num(a.profit),
            pct(a.quality),
          ])}
        />
        <small>
          {t(
            "Profit change compares Tide to the same run without the discount. Competitors revise prices every quarter using estimated logit demand. The country changes congestion through 2025 subscriptions per resident. All prices and profit are hypothetical units.",
            "يتغير ضغط الشبكة حسب الاشتراكات لكل فرد. الأسعار والأرباح افتراضية.",
          )}
        </small>
      </section>
      <section className="card">
        <h2>{t("Customer movements", "انتقال العملاء")}</h2>
        <Table
          h={["From → To", ...brand, "Investment", "Marketing", "Retention"]}
          r={now.map((a) => [
            a.name,
            ...a.moves,
            num(a.investment),
            a.ads,
            a.retention,
          ])}
        />
        <Save name="competition" value={{ code, settings: v, result, base }} />
      </section>
    </>
  );
}
function Graph() {
  const t = useT(),
    [v, set] = useState([6, 35, 2, 14]),
    [angle, turn] = useState(22),
    [focus, select] = useState(-1);
  const g = useMemo(() => graph(v[3], v[0], v[1], v[2]), [v]);
  const nodes = g.nodes.map((n) => {
    const a = (angle * Math.PI) / 180,
      z = (n.z - 0.5) * 150,
      x = ((Math.floor(n.id / 18) % 2) * 2 - 1) * 135 + (n.x - 0.5) * 210,
      y = (n.id < 36 ? -1 : 1) * 80 + (n.y - 0.5) * 135;
    const depth = Math.sin(a) * x + Math.cos(a) * z,
      scale = 800 / (800 - depth);
    return {
      ...n,
      x: 350 + (x * Math.cos(a) - z * Math.sin(a)) * scale,
      y: 215 + y * scale,
      scale,
    };
  });
  const active = nodes[focus] || g.order[0];
  return (
    <section className="card">
      <h2>{t("Cascading departures", "انتشار المغادرة")}</h2>
      <Controls
        spec={[
          [t("Rounds", "الجولات"), 0, 12],
          [t("Transmission %", "الانتشار"), 0, 100],
          [t("Cross-links %", "الروابط"), 0, 10],
          [t("Seed", "البذرة"), 1, 99],
        ]}
        v={v}
        set={set}
      />
      <svg
        className="graph7"
        viewBox="0 0 700 430"
        role="img"
        aria-label="Synthetic influence graph"
      >
        {nodes.flatMap((n) =>
          n.adj
            .filter((k) => k < n.id)
            .map((k) => (
              <line
                key={k + "-" + n.id}
                x1={n.x}
                y1={n.y}
                x2={nodes[k].x}
                y2={nodes[k].y}
                stroke={
                  active.id === k || active.id === n.id ? "#fff" : "#61d5ed44"
                }
              />
            )),
        )}
        {nodes.map((n) => (
          <circle
            key={n.id}
            cx={n.x}
            cy={n.y}
            r={(4 + n.central * 190) * n.scale}
            onClick={() => select(n.id)}
            stroke={n.id === active.id ? "white" : "#14304a"}
            strokeWidth={2}
            fill={
              n.exit >= 0
                ? "#ff546a"
                : ["#3ddcc9", "#78a0ff", "#f5c66a", "#b694ff"][
                    g.teams.indexOf(n.team) % 4
                  ]
            }
          >
            <title>{n.id}</title>
          </circle>
        ))}
      </svg>
      <div className="flex5">
        <Slider
          label={t("Rotation", "الدوران")}
          min={0}
          max={360}
          v={angle}
          set={turn}
        />
        <select
          aria-label="Node"
          value={active.id}
          onChange={(e) => select(+e.target.value)}
        >
          {g.order.map((a) => (
            <option key={a.id} value={a.id}>
              ID {a.id} · {pct(a.central)}
            </option>
          ))}
        </select>
      </div>
      <Stats
        values={[
          [
            t("Departures", "المغادرة"),
            nodes.filter((n) => n.exit >= 0).length + " / 72",
          ],
          [t("Communities", "المجتمعات"), g.teams.length],
          ["PageRank", pct(active.central)],
          [t("Neighbors", "الجيران"), active.adj.length],
        ]}
      />
      <p>
        {t(
          "Synthetic network only. Colors show label propagation groups. Red marks simulated departures starting at the highest PageRank node. A newly departed neighbor has one opportunity to influence a contact.",
          "شبكة اصطناعية فقط. يمثل الأحمر حالات المغادرة الافتراضية.",
        )}
      </p>
      <Save name="graph" value={{ v, nodes: g.nodes }} />
    </section>
  );
}
function Stream() {
  const t = useT(),
    [at, seek] = useState(800),
    [speed, rate] = useState(100),
    [event, inject] = useState(600),
    [learn, update] = useState(true),
    [running, start] = useState(false);
  useEffect(() => {
    if (running) {
      const id = setInterval(
        () => seek((i) => Math.min(10000, i + speed / 5)),
        200,
      );
      return () => clearInterval(id);
    }
  }, [running, speed]);
  useEffect(() => {
    if (at === 10000) start(false);
  }, [at]);
  const r = useMemo(() => {
    const a = performance.now(),
      events = replay(at, event, learn);
    return { ...events, ms: performance.now() - a };
  }, [at, event, learn]);
  return (
    <section className="card">
      <span className="pill5">
        {t("Synthetic replay · 256 accounts", "تدفق افتراضي")}
      </span>
      <h2>{t("Score before learning", "التقييم قبل التعلم")}</h2>
      <div className="flex5">
        <button
          className="primary"
          onClick={() => {
            if (at === 10000) seek(50);
            start(!running);
          }}
        >
          {running ? t("Pause", "توقف") : t("Start", "بدء")}
        </button>
        <button aria-pressed={learn} onClick={() => update(!learn)}>
          {learn ? "Online SGD" : "Frozen"}
        </button>
        <button onClick={() => inject(Math.min(9600, at))}>
          {t("Trigger outage", "إطلاق عطل")}
        </button>
        <button
          onClick={() => {
            start(false);
            seek(50);
          }}
        >
          {t("Rewind", "رجوع")}
        </button>
      </div>
      <div className="flex5">
        <Slider
          label={t("Event", "الحدث")}
          v={at}
          min={50}
          max={10000}
          set={seek}
        />
        <Slider
          label={t("Events / s", "حدث في الثانية")}
          min={25}
          max={500}
          step={25}
          v={speed}
          set={rate}
        />
      </div>
      <Stats
        values={[
          ["Brier", r.brier.toFixed(4)],
          [t("Alerts ≥ 45%", "تنبيهات"), r.alarm],
          [t("Replay ms", "زمن المعالجة"), num(r.ms)],
          ["Events / ms", num(at / Math.max(0.1, r.ms))],
        ]}
      />
      <Chart series={[r.losses]} labels={["Cumulative Brier · 50 events"]} />
      <p role="status">
        {t("Simulated incident", "العطل")} {event}–{event + 399} ·{" "}
        {at >= event && at < event + 400
          ? t("Active", "نشط")
          : t("Normal", "طبيعي")}
      </p>
      <Table
        h={["#", "ID", "Drop", "EMA", "Risk", "Outcome"]}
        r={r.events
          .slice()
          .reverse()
          .map((a) => [a.i, a.id, a.drop, pct(a.lag), pct(a.p), a.y])}
      />
      <small>
        {t(
          "Replay rebuilds the prefix from a fixed seed. Outcomes are immediate synthetic labels. Timing measures in-browser computation only.",
          "إعادة بناء حتمية للأحداث. النتائج محاكاة والزمن للمعالجة المحلية.",
        )}
      </small>
      <Save name="stream" value={r} />
    </section>
  );
}
function Placement({ code, pick }: Props) {
  const t = useT(),
    [step, budget] = useState(() => universeParam("budget", 1, 0, 4)),
    [solver, choose] = useState("MILP"),
    [carbon, factor] = useState(400),
    [power, watts] = useState(3);
  const group = sites[code][step],
    a = group[solver as keyof typeof group];
  const frontier = sites[code].flatMap((g) =>
    Object.entries(g).map(([method, r]) => ({
      ...r,
      method,
      k: r.sites.length,
    })),
  );
  const efficient = frontier.filter(
    (a) =>
      !frontier.some(
        (b) =>
          b.k <= a.k &&
          b.covered >= a.covered &&
          b.remaining >= a.remaining &&
          (b.covered > a.covered || b.k < a.k || b.remaining > a.remaining),
      ),
  );
  const pop = geo[code].reduce((s, v) => s + v[3], 0),
    energy = a.sites.length * power * 8760;
  return (
    <section className="card">
      <h2>{t("Maximum coverage challenge", "تحدي التغطية القصوى")}</h2>
      <div className="flex5">
        <Country code={code} onChange={pick} />
        <a href={"#universe?market=" + code + "&budget=" + step}>
          {t("Test MILP sites", "اختبار المواقع")} ↗
        </a>
        <select
          aria-label="Site budget"
          value={step}
          onChange={(e) => budget(+e.target.value)}
        >
          {[3, 5, 7, 9, 12].map((n, i) => (
            <option value={i} key={i}>
              {n} sites
            </option>
          ))}
        </select>
        <select
          aria-label="Solver"
          value={solver}
          onChange={(e) => choose(e.target.value)}
        >
          {Object.keys(group).map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </div>
      <Stats
        values={[
          [t("Reach", "التغطية"), pct(a.covered / pop)],
          [t("Overlap", "التداخل"), pct(a.redundant / pop)],
          [t("Worst single failure", "فقدان موقع"), pct(a.remaining / pop)],
          [
            t("Optimality gap", "فجوة الحل"),
            pct(1 - a.covered / group.MILP.covered),
          ],
        ]}
      />
      <div className="pair7">
        <svg
          className="graph7"
          viewBox="0 0 240 240"
          role="img"
          aria-label="Facility coverage"
        >
          {geo[code].map((p, i) => (
            <rect
              key={i}
              x={(i % 24) * 10}
              y={Math.floor(i / 24) * 10}
              width="9"
              height="9"
              fill="#46dcca"
              opacity={Math.min(1, Math.log1p(p[3]) / 11)}
            />
          ))}
          {a.sites.map((i) => (
            <g
              key={i}
              transform={
                "translate(" +
                (25 + 40 * (i % 6)) +
                " " +
                (25 + 40 * Math.floor(i / 6)) +
                ")"
              }
            >
              <circle
                r="45"
                fill="#78aaff21"
                stroke="#a6caff"
                strokeWidth=".75"
              />
              <circle r="3" fill="#ffd38d" />
            </g>
          ))}
        </svg>
        <div>
          <Table
            h={["Method", "Reach", "Overlap", "After failure"]}
            r={Object.entries(group).map(([k, p]) => [
              k,
              pct(p.covered / pop),
              pct(p.redundant / pop),
              pct(p.remaining / pop),
            ])}
          />
          <p>
            {t(
              "Amber sites and assumed 13.5 km radii over modeled 2020 population. No propagation or capacity constraints. MILP is exact for these 36 candidate sites.",
              "٣٦ موقعاً مرشحاً بنطاق افتراضي دون قيود السعة.",
            )}
          </p>
        </div>
      </div>
      <div className="flex5">
        <Slider label="kW / site" v={power} set={watts} max={10} min={1} />
        <Slider label="g CO₂e / kWh" v={carbon} set={factor} max={900} />
      </div>
      <Stats
        values={[
          ["kWh / year", num(energy)],
          ["t CO₂e / year", num((energy * carbon) / 1e6)],
        ]}
      />
      <details>
        <summary>
          {t(
            "Pareto frontier · reach, resilience and site count",
            "مقارنة التغطية والمرونة وعدد المواقع",
          )}
        </summary>
        <Table
          h={["Sites", "Method", "Reach", "After failure"]}
          r={efficient.map((p) => [
            p.k,
            p.method,
            pct(p.covered / pop),
            pct(p.remaining / pop),
          ])}
        />
      </details>
      <Save
        name="coverage"
        value={{ code, solver, a, energy, carbon, efficient }}
      />
    </section>
  );
}
const keys = Object.keys(data.data) as (keyof typeof data.data)[];
function World() {
  const t = useT(),
    [k, metric] = useState(0),
    [year, set] = useState(2024),
    [country, pick] = useState("ARE"),
    [other, compare] = useState("SGP");
  const title = [
    "Mobile / 100",
    "Fixed broadband / 100",
    "Internet %",
    "Mobile lines",
    "Population",
  ];
  const value = (c: string, y: number) =>
    (data.data as Record<string, Record<string, (null | number)[]>>)[c][y][k];
  const ranks = keys
    .flatMap((c) => {
      const n = value(c, year);
      return n == null ? [] : [{ c, n }];
    })
    .sort((a, b) => b.n - a.n);
  const name = (c: string) =>
    new Intl.DisplayNames([t("en", "ar")], { type: "region" }).of(
      [
        "AE",
        "SA",
        "BH",
        "QA",
        "OM",
        "KW",
        "GB",
        "DE",
        "FR",
        "ES",
        "IT",
        "NL",
        "US",
        "CA",
        "MX",
        "SG",
        "ID",
        "MY",
        "PH",
        "TH",
        "VN",
        "IN",
        "CN",
        "KR",
        "JP",
        "AU",
        "BR",
        "ZA",
        "EG",
        "TR",
      ][keys.indexOf(c as (typeof keys)[number])],
    );
  return (
    <section className="card">
      <h2>{t("Thirty markets · 2000–2025", "ثلاثون سوقاً")}</h2>
      <div className="flex5">
        <select
          aria-label="Indicator"
          value={k}
          onChange={(e) => metric(+e.target.value)}
        >
          {title.map((n, i) => (
            <option key={i} value={i}>
              {n}
            </option>
          ))}
        </select>
        <Slider
          label={t("Benchmark year", "السنة")}
          min={2000}
          max={2025}
          v={year}
          set={set}
        />
      </div>
      <div className="flex5">
        {[country, other].map((v, i) => (
          <select
            key={i}
            aria-label={"Country " + i}
            value={v}
            onChange={(e) => (i ? compare : pick)(e.target.value)}
          >
            {keys.map((c) => (
              <option key={c} value={c}>
                {name(c)}
              </option>
            ))}
          </select>
        ))}
      </div>
      <Table
        h={["Market", "2000", "2010", "2020", "Focus"]}
        r={[country, other].map((c) => [
          c,
          ...[2000, 2010, 2020, year].map((y) => {
            const n = value(c, y);
            return n == null ? "—" : compact(n);
          }),
        ])}
      />
      <small>
        {ranks.length} / 30 ·{" "}
        <a href={data.sources[k].link}>World Bank WDI ↗</a> ·{" "}
        {data.sources[k].updated} ·{" "}
        {t("Missing values excluded", "استبعاد القيم المفقودة")}
      </small>
      <details open>
        <summary>
          {t("Affordability · ITU 2025", "القدرة على تحمل التكلفة · ٢٠٢٥")}
        </summary>
        <Table
          h={["Market", "Mobile 5 GB", "Fixed 5 GB"]}
          r={[country, other].map((c) => [
            c,
            ...prices.data[c as keyof typeof prices.data].map((n) =>
              n == null ? "—" : num(n) + "%",
            ),
          ])}
        />
        <small>
          {t(
            "2025 monthly basket as a share of monthly GNI per capita. Independent of the year slider.",
            "سعر السلة الشهرية لعام ٢٠٢٥ نسبة إلى الدخل القومي للفرد. مستقل عن اختيار السنة.",
          )}{" "}
          <a href="https://www.itu.int/en/ITU-D/Statistics/Pages/ICTprices/default.aspx">
            ITU ICT Price Baskets ↗
          </a>
        </small>
      </details>
      {ranks.map(({ c, n }, i) => (
        <div className="bar5" key={c} title={name(c)}>
          <span>
            {i + 1} · {c}
          </span>
          <i>
            <i
              style={{
                width: pct(n / ranks[0].n),
                background:
                  c === country
                    ? "#e99836"
                    : c === other
                      ? "#08a88d"
                      : undefined,
              }}
            />
          </i>
          <b>{compact(n)}</b>
        </div>
      ))}
      <Save name="ranking" value={{ year, indicator: title[k], ranks }} />
    </section>
  );
}
function Papers() {
  const t = useT(),
    [alert, set] = useState(1),
    v = results.alerts[alert];
  const link =
    "https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/main/";
  return (
    <>
      <section className="card">
        <span className="pill5">01 / Transfer</span>
        <h2>
          {t(
            "Does tenure travel across benchmarks?",
            "هل تنتقل دلالة مدة الاشتراك؟",
          )}
        </h2>
        <p>
          {t(
            "Tenure alone ranked the IBM test sample substantially better than the Iranian sample. Density weighting changed the Brier score but left rank unchanged. Population, label and collection differences confound attribution.",
            "تختلف النتائج حسب العينة وتعريف المغادرة. لم يغير الترجيح ترتيب المخاطر.",
          )}
        </p>
        <Table
          h={["Fit", "Test", "Weighted", "N", "AUC", "Brier"]}
          r={transfer.map((a) => [
            a.source,
            a.target,
            a.adapted ? "✓" : "—",
            a.n,
            a.auc.toFixed(3),
            a.brier.toFixed(4),
          ])}
        />
        <div className="flex5">
          <a href={link + "docs/V7.md"}>Methods ↗</a>
          <a href="/research.ipynb" download>
            Jupyter ↓
          </a>
          <a href={link + "CITATION.cff"}>Citation ↗</a>
        </div>
      </section>
      <section className="card">
        <span className="pill5">02 / IBM · n = 1,409</span>
        <h2>{t("Challenger models", "النماذج البديلة")}</h2>
        <Table
          h={["Model", "AUC", "Brier", "Worst group Brier", "Parameters"]}
          r={Object.entries(results.models)
            .sort((a, b) => a[1].brier - b[1].brier)
            .map(([name, v]) => [
              name,
              v.auc.toFixed(4),
              v.brier.toFixed(4),
              v.worst.toFixed(4),
              v.params,
            ])}
        />
        <small>
          {t(
            "Worst group compares senior status groups. The frozen probe count excludes the encoder. Attention is based on feature similarity. All experiments use one split.",
            "تستخدم المقارنة فئات العمر وتقسيماً واحداً للبيانات.",
          )}
        </small>
        <h3>{t("Anomaly overlap", "تداخل الحالات الشاذة")}</h3>
        <select
          aria-label="Anomaly percentile"
          value={alert}
          onChange={(e) => set(+e.target.value)}
        >
          {results.alerts.map((r, i) => (
            <option key={i} value={i}>
              {pct(r[0])}
            </option>
          ))}
        </select>
        <Stats
          values={[
            ["VAE", v[1]],
            ["Isolation Forest", v[2]],
            [t("Both", "كلاهما"), v[3]],
          ]}
        />
        <p>
          {t(
            "Counts above validation cutoffs. No confirmed anomaly labels.",
            "عدد الحالات فوق حدود التحقق. لا تتوفر تسميات مؤكدة.",
          )}
        </p>
        <Chart
          labels={["Discrete survival · six-month bins"]}
          series={[results.curve]}
        />
        <small>
          {t(
            "Illustrative neural hazard fit using snapshot tenure. Survival is reconstructed and cannot validate future exits.",
            "منحنى محاكاة يعتمد على مدة الاشتراك.",
          )}{" "}
          NLL {results.nll.toFixed(3)}
        </small>
      </section>
      <section className="card">
        <span className="pill5">03 / WDI</span>
        <h2>{t("Annual mobile growth forecasts", "توقعات نمو المحمول")}</h2>
        <Chart
          labels={["Fusion", "Zero growth", "Last growth"]}
          series={["fusion", "flat", "trend"].map((k) =>
            results.annual.map((v) => v[k as keyof typeof v]),
          )}
        />
        <Table
          h={["Year", "Markets", "Fusion", "Zero growth", "Last growth"]}
          r={results.annual.map((v) => [
            v.year,
            v.n,
            ...[v.fusion, v.flat, v.trend].map(num),
          ])}
        />
        <small>
          {t(
            "Mean absolute error in 100 × log growth. Expanding training windows end before the reported year. Lower is better.",
            "متوسط الخطأ المطلق في النمو اللوغاريتمي.",
          )}
        </small>
        <Save name="research" value={results} />
      </section>
    </>
  );
}
const Workspace = dynamic(() => import("./workspace7"), { ssr: false });
export default function Seven({ code, pick, id }: Props & { id: string }) {
  const props = { code, pick };
  return (
    <div className="five seven">
      {id === "command" ? (
        <Globe {...props} />
      ) : id === "economy" ? (
        <Economy {...props} />
      ) : id === "graph" ? (
        <Graph />
      ) : id === "stream" ? (
        <Stream />
      ) : id === "placement" ? (
        <Placement {...props} />
      ) : id === "world" ? (
        <World />
      ) : id === "query" ? (
        <Database />
      ) : id === "papers" ? (
        <Papers />
      ) : (
        <Workspace />
      )}
      <div className="nav7">
        {[
          "command",
          "economy",
          "graph",
          "stream",
          "placement",
          "world",
          "query",
          "papers",
          "workspace",
        ].map((k) => (
          <a
            key={k}
            href={"#" + k}
            aria-current={id === k ? "page" : undefined}
          >
            {k}
          </a>
        ))}
      </div>
    </div>
  );
}
