"use client";
import { useEffect, useState, useRef } from "react";
import {
  Search,
  Sun,
  Moon,
  PanelLeft,
  Presentation,
  X,
  ChevronRight,
  ArrowUpRight,
  Play,
} from "lucide-react";
import { useT } from "./common";
import { plans } from "../lib/plans";
import { codes, markets, networks } from "../lib/catalog";
import dynamic from "next/dynamic";
import type { Code } from "../lib/catalog";
const Atlas = dynamic(() => import("./atlas"), { ssr: false });
export function Hero({ code, pick }: { code: Code; pick: (c: Code) => void }) {
  const t = useT();
  return (
    <div className="launch">
      <Atlas code={code} pick={pick} mini />
      <div className="launchText">
        <small>
          GULFSIGNAL &nbsp; / &nbsp; 10 &nbsp; &nbsp; • &nbsp; &nbsp; GCC
        </small>
        <h2>
          {t("Six markets.", "ستة أسواق.")}
          <br />
          <em>{t("One connected Gulf.", "خليج واحد متصل.")}</em>
        </h2>
        <p>
          {t(
            "Explore 26 years of telecom data across the Gulf.",
            "استكشف بيانات الاتصالات في الخليج عبر 26 عاماً.",
          )}
        </p>
        <div className="row">
          <a href="#atlas">
            {t("Explore in 3D", "استكشف المجسم")} <ArrowUpRight size={16} />
          </a>
          <a href="#command">
            {t("Command centre", "مركز القيادة")} <ArrowUpRight size={16} />
          </a>
          <a href="#terrain">
            {t("City twin", "التوأم الحضري")} <ArrowUpRight size={16} />
          </a>
          <button onClick={() => window.dispatchEvent(new Event("tour"))}>
            <Play size={14} />
            {t("Guided tour", "جولة")}
          </button>
        </div>
      </div>
    </div>
  );
}
export function Controls({
  labels,
  pages,
}: {
  labels: string[];
  pages: string[];
}) {
  const t = useT(),
    dialog = useRef<HTMLDialogElement>(null),
    [q, query] = useState(""),
    [night, set] = useState(false),
    [step, next] = useState(-1),
    [recent, save] = useState<string[]>([]);
  const tour = [
    [
      "atlas",
      t(
        "Rotate the globe and compare mobile adoption.",
        "قارن استخدام الجوال.",
      ),
    ],
    [
      "compare",
      t("Check published carrier disclosures.", "راجع إفصاحات المشغلين."),
    ],
    [
      "predict",
      t(
        "Change a sample contract to inspect the score.",
        "غيّر العقد لمراجعة الدرجة.",
      ),
    ],
    [
      "frontier",
      t("Compare errors at a fixed alert threshold.", "قارن أخطاء النماذج."),
    ],
    ["twin", t("Stress-test a retention budget.", "اختبر ميزانية الاستبقاء.")],
    ["trust", t("Review evidence and reproducibility.", "راجع الأدلة.")],
  ];
  const [route95, onRoute95] = useState("");
  const actions95 = (
    route95 === "arena"
      ? [
          ["present", t("Present briefing", "عرض التقرير")],
          ["report", t("Download bilingual report", "تنزيل التقرير")],
          ["undo", t("Undo quarter", "تراجع عن الربع")],
        ]
      : route95 === "workspace"
        ? [
            ["swap", t("Swap panes", "تبديل اللوحات")],
            ["export", t("Export layout", "تصدير التخطيط")],
            ["undo", t("Undo layout", "تراجع عن التخطيط")],
            ["present", t("Present layout", "عرض التخطيط")],
          ]
        : []
  ).filter(([, name]) => name.toLowerCase().includes(q.trim().toLowerCase()));
  function action95(name: string) {
    dialog.current?.close();
    window.dispatchEvent(new CustomEvent("action95", { detail: name }));
  }
  function show() {
    onRoute95(location.hash.slice(1).split("?")[0]);
    query("");
    dialog.current?.showModal();
  }
  useEffect(() => {
    if ("serviceWorker" in navigator && process.env.NODE_ENV === "production")
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    function key(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        show();
      }
      if (e.key === "Escape" && !document.querySelector("dialog[open]")) {
        document.body.classList.remove("present");
        if (
          window.parent !== window &&
          document.documentElement.classList.contains("embedded7")
        )
          window.parent.postMessage("gs-exit-95", location.origin);
      }
    }
    function begin() {
      next(0);
      location.hash = "atlas";
    }
    function remember() {
      try {
        const a = location.hash.slice(1).split("?")[0],
          list = Array.from(
            new Set([
              a,
              ...(localStorage.getItem("gsRecent") || "").split(","),
            ]),
          )
            .filter((x) => pages.includes(x))
            .slice(0, 4);
        save(list);
        localStorage.setItem("gsRecent", list.join(","));
      } catch {}
    }
    try {
      document.documentElement.classList.toggle(
        "contrast",
        localStorage.getItem("gsContrast") === "1",
      );
      const dark = localStorage.getItem("gsTheme") === "night";
      set(dark);
      document.documentElement.classList.toggle("night", dark);
    } catch {}
    remember();
    window.addEventListener("hashchange", remember);
    window.addEventListener("keydown", key);
    window.addEventListener("tour", begin);
    return () => {
      window.removeEventListener("hashchange", remember);
      window.removeEventListener("keydown", key);
      window.removeEventListener("tour", begin);
    };
  }, []);
  const results =
    q.trim().length >= 2
      ? [
          ...codes.flatMap((c) =>
            networks[c].map(([brand]) => ({
              label: markets[c][0] + " " + markets[c][1] + " · " + brand,
              page: "operators",
              brand,
              c,
            })),
          ),
          ...plans.map((p) => ({
            label: p.c + " · " + p.brand + " · " + p.name + " · " + p.gb + "GB",
            page: "plans",
            brand: p.brand,
            c: p.c,
          })),
        ]
          .filter((o) => o.label.toLowerCase().includes(q.trim().toLowerCase()))
          .slice(0, 10)
      : [];
  const link = (r: (typeof results)[number]) =>
    "#" + r.page + "?market=" + r.c + "&brand=" + encodeURIComponent(r.brand);
  const hits = pages
    .filter((p, i) =>
      (p + " " + labels[i]).toLowerCase().includes(q.trim().toLowerCase()),
    )
    .sort((a, b) => Number(recent.includes(b)) - Number(recent.includes(a)));
  return (
    <>
      <button
        className="wide"
        aria-label={t("Collapse navigation", "طي القائمة")}
        onClick={() => document.body.classList.toggle("fold")}
      >
        <PanelLeft size={16} />
      </button>
      <button aria-label={t("Search workspaces", "البحث")} onClick={show}>
        <Search size={16} />
        <span className="wide">Ctrl K</span>
      </button>
      <button
        aria-label={t("Toggle theme", "المظهر")}
        onClick={() => {
          set(!night);
          document.documentElement.classList.toggle("night", !night);
          try {
            localStorage.setItem("gsTheme", night ? "day" : "night");
          } catch {}
        }}
      >
        {night ? <Sun size={16} /> : <Moon size={16} />}
      </button>
      <button
        aria-label={t("Presentation", "عرض تقديمي")}
        className="wide"
        onClick={() => document.body.classList.toggle("present")}
      >
        <Presentation size={16} />
      </button>
      <dialog
        className="finder3"
        ref={dialog}
        aria-label={t("Find a workspace", "ابحث عن مساحة")}
      >
        <div className="row">
          <input
            type="search"
            autoFocus
            aria-label="Search"
            placeholder={t("Find a workspace…", "بحث…")}
            value={q}
            onChange={(e) => query(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") e.preventDefault();
              if (e.key === "Enter" && q.trim() && actions95.length) {
                action95(actions95[0][0]);
                return;
              }
              if (e.key === "Enter" && (hits[0] || results[0])) {
                location.hash = hits[0] || link(results[0]);
                dialog.current?.close();
              }
            }}
          />
          <button
            aria-label="Close search"
            onClick={() => dialog.current?.close()}
          >
            <X size={15} />
          </button>
        </div>
        <button
          onClick={() => {
            const on = document.documentElement.classList.toggle("contrast");
            try {
              localStorage.setItem("gsContrast", on ? "1" : "0");
            } catch {}
          }}
        >
          {t("Toggle high contrast", "تباين عالٍ")}
        </button>
        {actions95.map(([a, name]) => (
          <button key={a} onClick={() => action95(a)}>
            {name}
          </button>
        ))}
        {!results.length && !hits.length && !actions95.length && (
          <p>{t("No matching workspace", "لا توجد نتائج")}</p>
        )}
        {hits.map((p) => (
          <a href={"#" + p} key={p} onClick={() => dialog.current?.close()}>
            {labels[pages.indexOf(p)]}{" "}
            <small>{recent.includes(p) ? t("Recent", "حديث") : "↗"}</small>
          </a>
        ))}
        {results.map((r, i) => (
          <a key={i} href={link(r)} onClick={() => dialog.current?.close()}>
            {r.label}
          </a>
        ))}
      </dialog>
      {step >= 0 && (
        <div className="guide">
          <b>{step + 1}/6</b>
          {tour[step][1]}
          <button
            aria-label={t("Next tour step", "التالي")}
            onClick={() => {
              if (step === 5) next(-1);
              else {
                location.hash = tour[step + 1][0];
                next(step + 1);
              }
            }}
          >
            <ChevronRight />
          </button>
          <button
            aria-label={t("End tour", "إنهاء الجولة")}
            onClick={() => next(-1)}
          >
            <X size={16} />
          </button>
        </div>
      )}
    </>
  );
}
