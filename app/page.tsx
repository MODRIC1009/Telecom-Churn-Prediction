"use client";
import { Journeys, CaseRail } from "./journeys10";
import { Hero, Controls } from "./controls";
import dynamic from "next/dynamic";
import {
  Trophy,
  Atom,
  Building2,
  ScanLine,
  Orbit,
  Microscope,
  SlidersHorizontal,
  ShieldCheck,
  ChartNetwork,
  PanelsTopLeft,
  FolderSearch,
  Hexagon,
  Split,
  Bot,
  Workflow,
  UsersRound,
  Boxes,
  BrainCircuit,
  Waypoints,
  Scale,
  Activity,
  Landmark,
  TestTubeDiagonal,
} from "lucide-react";
import { useEffect, useState } from "react";
import {
  LayoutDashboard,
  RadioTower,
  Layers,
  ChartNoAxesCombined,
  ScanFace,
  Files,
  FlaskConical,
  Database,
  Printer,
  Languages,
  Menu,
  Target,
  ChevronRight,
  Globe2,
  ArrowUpRight,
  ArrowDownRight,
  Smartphone,
  Wifi,
  Users,
  Download,
  Signal,
  Columns3,
  TowerControl,
  Coins,
  MessagesSquare,
} from "lucide-react";
import { codes, Code, markets, networks } from "../lib/catalog";
import {
  Language,
  useT,
  panel,
  compact,
  num,
  Line,
  Flag,
  download,
} from "./common";
import paths from "../lib/paths.json";
import { Coverage, Compare, Finder } from "./intelligence";
import { Voice, Lifetime } from "./tools";
import { Travel } from "./roaming";
import { Directory, Forecast, Sources } from "./markets";
import { Predict, Batch, Retention, Research } from "./lab";
const Atlas = dynamic(() => import("./atlas"), { ssr: false });
const Desk = dynamic(() => import("./desk"));
const Five = dynamic(() => import("./five"), { ssr: false });
const Six = dynamic(() => import("./six"), { ssr: false });
const Arena = dynamic(() => import("./arena95"), { ssr: false });
const Scientist = dynamic(() => import("./scientist9"), { ssr: false });
const Universe = dynamic(() => import("./universe85"), { ssr: false });
const Oracle = dynamic(() => import("./oracle8"), { ssr: false });
const Seven = dynamic(() => import("./seven"), { ssr: false });
const pages = [
  "overview",
  "operators",
  "compare",
  "coverage",
  "plans",
  "roaming",
  "forecast",
  "predict",
  "batch",
  "retention",
  "value",
  "feedback",
  "research",
  "sources",
  "atlas",
  "frontier",
  "twin",
  "trust",
  "segments",
  "desk",
  "profile",
  "cells",
  "causal",
  "cohorts",
  "copilot",
  "pipeline",
  "terrain",
  "neural",
  "policy",
  "privacy",
  "drift",
  "tests",
  "strategy",
  "command",
  "economy",
  "graph",
  "stream",
  "placement",
  "world",
  "query",
  "papers",
  "workspace",
  "oracle",
  "universe",
  "scientist",
  "arena",
];
const icons = [
  LayoutDashboard,
  RadioTower,
  Columns3,
  TowerControl,
  Layers,
  Globe2,
  ChartNoAxesCombined,
  ScanFace,
  Files,
  Target,
  Coins,
  MessagesSquare,
  FlaskConical,
  Database,
  Orbit,
  Microscope,
  SlidersHorizontal,
  ShieldCheck,
  ChartNetwork,
  PanelsTopLeft,
  FolderSearch,
  Hexagon,
  Split,
  UsersRound,
  Bot,
  Workflow,
  Boxes,
  BrainCircuit,
  Waypoints,
  Scale,
  Activity,
  TestTubeDiagonal,
  Landmark,
  Orbit,
  Landmark,
  Waypoints,
  Activity,
  TowerControl,
  Globe2,
  Database,
  Microscope,
  PanelsTopLeft,
  ScanLine,
  Building2,
  Atom,
  Trophy,
];
export default function Page() {
  const [ar, toggle] = useState(false);
  useEffect(() => {
    try {
      document.documentElement.classList.toggle(
        "calm10",
        localStorage.getItem("gsCalm10") === "1",
      );
      toggle(localStorage.getItem("lang") === "ar");
    } catch {}
  }, []);
  useEffect(() => {
    document.documentElement.lang = ar ? "ar" : "en";
    document.documentElement.dir = ar ? "rtl" : "ltr";
  }, [ar]);
  return (
    <Language.Provider value={ar}>
      <Shell
        toggle={() => {
          try {
            localStorage.setItem("lang", ar ? "en" : "ar");
          } catch {}
          toggle(!ar);
        }}
      />
    </Language.Provider>
  );
}
function Shell({ toggle }: { toggle: () => void }) {
  const t = useT(),
    [page, set] = useState(0),
    [route, keyRoute] = useState(""),
    [open, menu] = useState(false),
    [code, pick] = useState<Code>("ARE");
  const labels = [
    t("Market overview", "نظرة على السوق"),
    t("Operators", "شركات الاتصالات"),
    t("Compare carriers", "مقارنة المشغلين"),
    t("Network reach", "تغطية الشبكات"),
    t("Plan finder", "مقارنة الباقات"),
    t("Roaming", "التجوال"),
    t("Forecasts", "التوقعات"),
    t("Churn predictor", "مخاطر المغادرة"),
    t("Batch scoring", "تحليل الملفات"),
    t("Retention studio", "استبقاء العملاء"),
    t("Customer value", "قيمة العميل"),
    t("Feedback", "آراء العملاء"),
    t("Model lab", "مختبر النماذج"),
    t("Data sources", "مصادر البيانات"),
    t("Gulf explorer", "مجسم الخليج"),
    t("Model arena", "مقارنة النماذج"),
    t("Decision simulator", "محاكاة القرار"),
    t("Trust centre", "مركز الثقة"),
    t("Segmentation", "التجميع"),
    t("Briefing studio", "استوديو التقارير"),
    t("Dataset studio", "تحليل البيانات"),
    t("Cell atlas", "أطلس الخلايا"),
    t("Causal lab", "مختبر الأثر"),
    t("Subscriber simulator", "محاكي المشتركين"),
    t("AI copilot", "المساعد الذكي"),
    t("Model operations", "تشغيل النماذج"),
    t("City twin", "التوأم الحضري"),
    t("Deep benchmarks", "مقارنة النماذج العميقة"),
    t("Policy arena", "مقارنة السياسات"),
    t("Privacy lab", "مختبر الخصوصية"),
    t("Drift monitor", "مراقبة الانحراف"),
    t("Experiment lab", "مختبر التجارب"),
    t("Strategy room", "غرفة الاستراتيجية"),
    t("Command centre", "مركز القيادة"),
    t("Operator economy", "اقتصاد المشغلين"),
    t("Influence graph", "شبكة التأثير"),
    t("Event stream", "تدفق الأحداث"),
    t("Site optimizer", "تحسين المواقع"),
    t("Global benchmarks", "المقارنات العالمية"),
    t("Analytics studio", "استوديو التحليلات"),
    t("Research library", "مكتبة الأبحاث"),
    t("Workspace studio", "استوديو العمل"),
    t("Oracle analyst", "محلل أوراكل"),
    t("Network universe", "عالم الشبكات"),
    t("Research scientist", "مختبر الباحث"),
    t("CEO arena", "ساحة الإدارة"),
  ];
  useEffect(() => {
    const read = () => {
      keyRoute(location.hash);
      set(Math.max(0, pages.indexOf(location.hash.slice(1).split("?")[0])));
      const market = new URLSearchParams(location.hash.split("?")[1]).get(
        "market",
      ) as Code;
      const guided =
        new URLSearchParams(location.hash.split("?")[1]).get("case") === "10" &&
        window.gsCase10;
      if (guided) pick(guided.market);
      else if (codes.includes(market)) pick(market);
      menu(false);
      window.scrollTo(0, 0);
    };
    read();
    window.addEventListener("hashchange", read);
    return () => window.removeEventListener("hashchange", read);
  }, []);
  const props = { code, pick };
  return (
    <>
      <aside className={open ? "open" : ""}>
        <a className="brand" href="#overview">
          <b>
            <Signal strokeWidth={3} size={28} />
          </b>{" "}
          GulfSignal
        </a>
        <nav>
          {[
            0, 45, 44, 43, 42, 33, 34, 41, 38, 26, 14, 21, 1, 2, 3, 4, 5, 6, 7,
            8, 20, 18, 23, 9, 16, 10, 11, 12, 40, 35, 36, 37, 39, 15, 22, 24,
            19, 25, 17, 13, 27, 28, 29, 30, 31, 32,
          ].map((i) => {
            const label = labels[i];
            const Icon = icons[i];
            return (
              <div key={label}>
                {[0, 7, 12, 27].includes(i) && (
                  <small>
                    {i === 27
                      ? t("Research edition", "نسخة الأبحاث")
                      : i === 0
                        ? t("Market intelligence", "تحليل السوق")
                        : i === 7
                          ? t("Customer analytics", "تحليل العملاء")
                          : t("Research", "الأبحاث")}
                  </small>
                )}
                <a
                  title={label}
                  aria-label={label}
                  href={"#" + pages[i]}
                  aria-current={page === i ? "page" : undefined}
                  onClick={() => menu(false)}
                >
                  <Icon size={18} />
                  <span>{label}</span>
                </a>
              </div>
            );
          })}
        </nav>
        <div className="foot">
          <Globe2 size={19} />
          <div>
            GCC · 6 {t("markets", "أسواق")}
            <small>GulfSignal / 10.0</small>
          </div>
        </div>
      </aside>
      {open && (
        <button
          className="overlay"
          aria-label="Close"
          onClick={() => menu(false)}
        />
      )}
      <main>
        <header>
          <button
            className="mobile"
            aria-label="Menu"
            onClick={() => menu(true)}
          >
            <Menu />
          </button>
          <strong>GulfSignal</strong>
          <ChevronRight size={14} />
          <span>{labels[page]}</span>
          <div className="end" />
          <Controls labels={labels} pages={pages} />
          <button onClick={toggle}>
            <Languages size={16} />
            {t("العربية", "English")}
          </button>
          <button aria-label="Print / PDF" onClick={() => window.print()}>
            <Printer size={16} />
          </button>
        </header>
        <article>
          <div className="title">
            <div>
              <small className="eyebrow">
                {page < 7 || page === 14 || page === 21 || page === 26
                  ? t("GCC telecom intelligence", "اتصالات الخليج")
                  : page !== 13 && page !== 17
                    ? t("Research workspace", "مساحة الأبحاث")
                    : t("Evidence library", "مكتبة البيانات")}
              </small>
              <h1 aria-live="polite">{labels[page]}</h1>
            </div>
            {page === 0 && (
              <button
                className="primary"
                onClick={() => {
                  download(
                    "gcc.csv",
                    [
                      "iso,year,mobile,fixed,mobilePer100,internetPercent,population",
                      ...codes.flatMap((c) =>
                        Object.entries(panel[c]).map(([y, a]) =>
                          [c, y, ...a].join(","),
                        ),
                      ),
                    ].join("\n"),
                  );
                }}
              >
                <Download size={16} />
                {t("Export data", "تصدير البيانات")}
              </button>
            )}
          </div>
          <CaseRail route={route} />
          {
            [
              <Overview key="o" {...props} />,
              <Directory key={"d" + route} {...props} />,
              <Compare key="compare" />,
              <Coverage key="coverage" {...props} />,
              <Finder key={"p" + route} {...props} />,
              <Travel key="travel" />,
              <Forecast key="f" {...props} />,
              <Predict key="c" />,
              <Batch key="b" />,
              <Retention key="r" />,
              <Lifetime key="life" />,
              <Voice key="voice" />,
              <Research key="m" />,
              <Sources key="s" />,
              <Atlas key="atlas" {...props} />,
              ...pages
                .slice(15, 21)
                .map((id) => <Desk key={id + route} id={id} {...props} />),
              ...pages
                .slice(21, 26)
                .map((id) => <Five key={id} id={id} {...props} />),
              ...pages
                .slice(26, 33)
                .map((id) => <Six key={id} id={id} {...props} />),
              ...pages
                .slice(33, 42)
                .map((id) => <Seven key={id} id={id} {...props} />),
              <Oracle key={"oracle" + route} code={code} />,
              <Universe key="universe" {...props} />,
              <Scientist key={"scientist" + route} />,
              <Arena key={"arena" + route} {...props} />,
            ][page]
          }
          <footer>
            GulfSignal · {t("Independent research project", "مشروع بحثي مستقل")}{" "}
            <a href="#sources">
              {t("Sources & limitations", "المصادر والقيود")}
            </a>
          </footer>
        </article>
      </main>
    </>
  );
}
const pins: Record<Code, [number, number, number, number]> = {
  SAU: [302, 240, -12, 36],
  KWT: [357, 122, -20, -20],
  BHR: [420, 207, -62, -12],
  QAT: [434, 237, -31, 35],
  ARE: [516, 252, 20, -11],
  OMN: [576, 308, 24, 30],
};
function Overview({ code, pick }: { code: Code; pick: (c: Code) => void }) {
  const t = useT(),
    [scope, select] = useState<Code | "GCC">("GCC"),
    [year, setYear] = useState(2025),
    [metric, measure] = useState(0),
    [period, duration] = useState(10);
  const keys = scope === "GCC" ? codes : [scope];
  const sum = (y: number, k: number) =>
    keys.reduce((s, c) => s + Number(panel[c][y][k]), 0);
  const span = (k: number, n: number) =>
    k === 1 && keys.includes("SAU") ? Math.min(n, year - 2015) : n;
  const series = (k: number, count: number) => {
    const n = span(k, count);
    return Array.from({ length: n + 1 }, (_, i) => sum(year - n + i, k));
  };
  const labels = [
    t("Mobile subscriptions", "اشتراكات الجوال"),
    t("Fixed broadband", "النطاق العريض الثابت"),
    "",
    "",
    t("Population", "السكان"),
  ];
  const name = (c: Code) => t(markets[c][0], markets[c][1]);
  function change(c: Code | "GCC") {
    select(c);
    if (c !== "GCC") pick(c);
  }
  const areas = codes
    .slice()
    .sort((a, b) => Number(panel[b][year][0]) - Number(panel[a][year][0]));
  const growth = (k: number) => sum(year, k) / sum(year - 1, k) - 1;
  return (
    <>
      <Hero code={code} pick={pick} />
      <Journeys code={code} />
      <div className="toolbar">
        <select
          aria-label="Region"
          value={scope}
          onChange={(e) => change(e.target.value as Code | "GCC")}
        >
          <option value="GCC">{t("All GCC markets", "كل أسواق الخليج")}</option>
          {codes.map((c) => (
            <option key={c} value={c}>
              {name(c)}
            </option>
          ))}
        </select>
        <select
          aria-label="Year"
          value={year}
          onChange={(e) => setYear(+e.target.value)}
        >
          {Array.from({ length: 10 }, (_, i) => (
            <option key={i}>{2025 - i}</option>
          ))}
        </select>
        <small className="end">
          {t("Annual data · World Bank / ITU", "بيانات سنوية · البنك الدولي")}
        </small>
      </div>
      <div className="grid stats">
        {[0, 1, 4].map((k, i) => {
          const Icon = [Smartphone, Wifi, Users][i],
            color = ["#2466ef", "#009c84", "#8851e3"][i],
            up = growth(k) >= 0;
          return (
            <button
              className="card"
              key={k}
              onClick={() => measure(k)}
              aria-pressed={metric === k}
            >
              <div className="row">
                <i className="tile" style={{ color, background: color + "12" }}>
                  <Icon size={18} />
                </i>
                {labels[k]}
              </div>
              <h2 dir="ltr">{compact(sum(year, k))}</h2>
              <small className="row">
                <b className={up ? "positive" : "negative"}>
                  {up ? (
                    <ArrowUpRight size={14} />
                  ) : (
                    <ArrowDownRight size={14} />
                  )}
                  {Math.abs(growth(k) * 100).toFixed(1)}%
                </b>{" "}
                {t("vs", "مقابل")} {year - 1}
              </small>
              <Line mini color={color} a={series(k, 10)} />
            </button>
          );
        })}
      </div>
      <div className="grid two">
        <section className="map">
          <div className="row">
            <h3>{t("Explore the Gulf", "استكشف الخليج")}</h3>
            <button className="end" onClick={() => change("GCC")}>
              {t("All markets", "كل الأسواق")}
            </button>
          </div>
          <svg
            viewBox="105 74 590 340"
            direction="ltr"
            aria-label="Gulf region"
          >
            <defs>
              <pattern
                id="grid"
                width="32"
                height="32"
                patternUnits="userSpaceOnUse"
              >
                <path
                  d="M0 32V0H32"
                  stroke="#bddcff"
                  opacity=".14"
                  fill="none"
                />
              </pattern>
            </defs>
            {Object.entries(paths).map(([id, path]) => (
              <path
                d={path}
                key={id}
                stroke="#34536e"
                strokeWidth="1.3"
                fill={
                  !codes.includes(id as Code)
                    ? "#132c47"
                    : scope === id
                      ? "#1568c6"
                      : "#205079"
                }
                onClick={() => {
                  if (codes.includes(id as Code)) change(id as Code);
                }}
              />
            ))}
            <rect
              width="740"
              height="520"
              fill="url(#grid)"
              pointerEvents="none"
            />
            {codes.map((c) => {
              const [x, y, dx, dy] = pins[c];
              return (
                <g
                  key={c}
                  role="button"
                  aria-label={name(c)}
                  tabIndex={0}
                  onClick={() => change(c)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") change(c);
                  }}
                >
                  <circle cx={x} cy={y} r="17" fill="#38efda" opacity=".17" />
                  <circle
                    cx={x}
                    cy={y}
                    r="6"
                    fill="#35e6cc"
                    stroke="white"
                    strokeWidth="2"
                  />
                  <text x={x + dx} y={y + dy} textAnchor="middle">
                    {c === "ARE" ? t("UAE", "الإمارات") : name(c)}
                  </text>
                </g>
              );
            })}
          </svg>
          <div className="row caption">
            <i />
            {scope === "GCC"
              ? t("Select a market to filter", "اختر سوقاً للتصفية")
              : name(scope)}
            <a className="end" href="#operators">
              {t("Operators", "الشركات")} ↗
            </a>
          </div>
        </section>
        <section>
          <div className="row">
            <h3>{t("Market trends", "اتجاهات السوق")}</h3>
            <select
              aria-label="Period"
              className="end"
              value={period}
              onChange={(e) => duration(+e.target.value)}
            >
              {[5, 10, 15].map((n) => (
                <option value={n} key={n}>
                  {n} {t("years", "سنوات")}
                </option>
              ))}
            </select>
          </div>
          <p className="legend">
            {labels[metric]} · {scope}
          </p>
          <Line
            a={series(metric, period)}
            start={year - span(metric, period)}
          />
          <small>
            {year - span(metric, period)} – {year} · {num(sum(year, metric))}{" "}
            {labels[metric].toLowerCase()}
            {span(metric, period) < period && (
              <span>
                {" "}
                ?{" "}
                {t(
                  "Shortened to exclude missing years",
                  "تم تقصير الفترة لاستبعاد السنوات المفقودة",
                )}
              </span>
            )}
          </small>
        </section>
      </div>
      <section>
        <div className="row">
          <h3>{t("Market breakdown", "تفاصيل الأسواق")}</h3>
          <a className="end" href="#forecast">
            {t("View forecasts", "التوقعات")} ↗
          </a>
        </div>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  t("Market", "السوق"),
                  labels[0],
                  t("Share of GCC", "حصة الخليج"),
                  labels[1],
                  t("Mobile / 100 people", "لكل ١٠٠"),
                  t("Internet use", "استخدام الإنترنت"),
                ].map((s) => (
                  <th key={s}>{s}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {areas.map((c) => {
                const [m, b, p, u] = panel[c][year],
                  share =
                    (100 * Number(m)) /
                    codes.reduce((s, k) => s + Number(panel[k][year][0]), 0);
                return (
                  <tr key={c} className={scope === c ? "selected" : ""}>
                    <td>
                      <button onClick={() => change(c)}>
                        <Flag c={c} />
                        {name(c)}
                      </button>
                    </td>
                    <td>{num(Number(m))}</td>
                    <td>
                      <meter value={share} max="100" />
                      {share.toFixed(1)}%
                    </td>
                    <td>{num(Number(b))}</td>
                    <td>{p === null ? "—" : num(p)}</td>
                    <td>{u === null ? "—" : num(u) + "%"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <small>
          {t(
            "Subscriptions can exceed population. Dashes mark missing observations.",
            "قد تتجاوز الاشتراكات عدد السكان. تشير الشرطة إلى بيانات مفقودة.",
          )}
        </small>
      </section>
    </>
  );
}
