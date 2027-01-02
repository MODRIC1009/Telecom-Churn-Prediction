"use client";
import { light10 } from "../lib/quality10";
import { useEffect, useRef, useState } from "react";
import { Geography } from "./charts";
import { renderer } from "../lib/planet";
import coverage from "../lib/coverage.json";
import {
  geoMercator,
  geoOrthographic,
  geoPath,
  geoGraticule10,
  geoDistance,
} from "d3-geo";
import { feature } from "topojson-client";
import world from "world-atlas/countries-110m.json";
import { codes, Code, markets, networks } from "../lib/catalog";
import { useT, panel, compact, Flag } from "./common";
import { Maximize, Minus, Plus, RotateCcw, ArrowUpRight } from "lucide-react";
const countries = feature(
  world as any,
  world.objects.countries as any,
) as unknown as GeoJSON.FeatureCollection;
const center: Record<Code, [number, number]> = {
  SAU: [44, 24],
  ARE: [54.5, 24],
  KWT: [47.6, 29.4],
  OMN: [57.2, 21],
  BHR: [50.55, 26.1],
  QAT: [51.2, 25.25],
};
const ids: Record<number, Code> = {
  682: "SAU",
  784: "ARE",
  414: "KWT",
  512: "OMN",
  48: "BHR",
  634: "QAT",
};
const grid = geoGraticule10();
export default function Atlas({
  code,
  pick,
  mini = false,
}: {
  code: Code;
  pick: (c: Code) => void;
  mini?: boolean;
}) {
  const t = useT(),
    ref = useRef<HTMLCanvasElement>(null),
    gpu = useRef<HTMLCanvasElement>(null),
    engine = useRef<ReturnType<typeof renderer>>(undefined),
    [webgl, enable] = useState(false),
    [flat, mode] = useState(false),
    drag = useRef<number[]>([]),
    [angle, turn] = useState([51, 25]),
    [zoom, scale] = useState(mini ? 1 : 2.1),
    [year, date] = useState(2025),
    [metric, set] = useState(0),
    [play, start] = useState(false),
    [size, resize] = useState([500, 400]);
  const points = useRef<[Code, number, number][]>([]);
  const choose = (c: Code) => {
    pick(c);
    turn(center[c]);
    if (!mini) scale(4);
  };
  const name = (c: Code) => t(markets[c][0], markets[c][1]);
  const value = (c: Code) =>
    metric < 5
      ? panel[c][year][metric]
      : (coverage.rows.find(
          (a) => a[0] === c && a[1] === year && a[2] === metric - 3,
        )?.[3] as number | undefined);
  useEffect(() => {
    if (mini || light10()) return;
    const el = gpu.current!;
    function lost() {
      enable(false);
    }
    el.addEventListener("webglcontextlost", lost);
    try {
      engine.current = renderer(el, countries, ids);
      enable(!!engine.current);
    } catch {
      enable(false);
    }
    return () => {
      engine.current?.dispose();
      el.removeEventListener("webglcontextlost", lost);
    };
  }, [mini]);
  useEffect(() => {
    const obs = new ResizeObserver(([e]) =>
      resize([e.contentRect.width, e.contentRect.height]),
    );
    obs.observe(ref.current!);
    return () => obs.disconnect();
  }, []);
  useEffect(() => {
    if (play) {
      const timer = setInterval(
        () => date((y) => (y === 2025 ? 2000 : y + 1)),
        1050,
      );
      return () => clearInterval(timer);
    }
  }, [play]);
  useEffect(() => {
    const [w, h] = size,
      d = Math.min(devicePixelRatio, 2),
      el = ref.current!,
      ctx = el.getContext("2d");
    if (!ctx || !w) return;
    el.width = w * d;
    el.height = h * d;
    ctx.scale(d, d);
    const x = w / 2,
      y = h / 2,
      r = Math.min(w, h) * 0.456 * zoom,
      p = (flat ? geoMercator() : geoOrthographic())
        .translate([x, y])
        .scale(r)
        .rotate(flat ? [0, 0] : [-angle[0], -angle[1]])
        .center(flat ? [angle[0], angle[1]] : [0, 0])
        .precision(0.35),
      path = geoPath(p, ctx);
    const max = Math.max(1, ...codes.map((c) => value(c) ?? 0));
    const colors = Object.fromEntries(
      codes.map((c) => [
        c,
        mini
          ? c === code
            ? "#46e8d0"
            : "#1e99ae"
          : value(c) == null
            ? "#657388"
            : "hsl(" +
              (194 - (26 * Number(value(c))) / max) +
              ",69%," +
              (30 + (29 * Number(value(c))) / max) +
              "%)",
      ]),
    );
    if (webgl && !flat) {
      const g = gpu.current!;
      if (g.width !== el.width || g.height !== el.height) {
        g.width = el.width;
        g.height = el.height;
      }
      engine.current?.paint(code, angle, r * d, colors);
    } else {
      const sphere = { type: "Sphere" } as const;
      const grad = ctx.createRadialGradient(
        x - r * 0.25,
        y - r * 0.35,
        r * 0.1,
        x,
        y,
        r,
      );
      grad.addColorStop(0, "#164e75");
      grad.addColorStop(0.85, "#071e44");
      grad.addColorStop(1, "#247fb1");
      ctx.beginPath();
      path(sphere);
      ctx.shadowColor = "#109eea";
      ctx.shadowBlur = 29;
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.shadowBlur = 0;
      for (const f of countries.features) {
        const c = ids[Number(f.id)];
        ctx.beginPath();
        path(f);
        ctx.fillStyle = colors[c] || "#21507a";
        ctx.fill();
        ctx.strokeStyle = c ? "#a1fff1" : "#5589ae";
        ctx.lineWidth = c ? 1 : 0.48;
        ctx.stroke();
      }
      ctx.beginPath();
      path(grid);
      ctx.strokeStyle = "#99cfff32";
      ctx.lineWidth = 0.65;
      ctx.stroke();
    }
    points.current = [];
    for (const c of [...codes.filter((c) => c !== code), code]) {
      if (!flat && geoDistance(angle as [number, number], center[c]) > 1.55)
        continue;
      const [a, b] = p(center[c])!;
      points.current.push([c, a, b]);
      const height = mini ? 0 : Math.sqrt((value(c) ?? 0) / max) * h * 0.14;
      points.current.push([c, a, b - height]);
      ctx.strokeStyle = "#68f7ea";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(a, b);
      ctx.lineTo(a, b - height);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(a, b - height, c === code ? 4 : 2.4, 0, Math.PI * 2);
      ctx.fillStyle = "#fff";
      ctx.shadowColor = "#42ffda";
      ctx.shadowBlur = 9;
      ctx.fill();
      ctx.shadowBlur = 0;
      if (c === code && !mini) {
        ctx.fillStyle = "#041831";
        ctx.fillRect(a - 24, b - height - 30, 48, 21);
        ctx.fillStyle = "white";
        ctx.textAlign = "center";
        ctx.font = "bold 12px sans-serif";
        ctx.fillText(c, a, b - height - 15);
      }
    }
  }, [angle, zoom, size, metric, year, code, mini, webgl, flat]);
  const globe = (
    <canvas
      ref={ref}
      aria-label={t("Gulf globe · drag to rotate", "مجسم الخليج")}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = [e.clientX, e.clientY, ...angle];
      }}
      onPointerMove={(e) => {
        const [x, y, a, b] = drag.current;
        if (x !== undefined)
          turn([
            a - ((e.clientX - x) * 0.3) / zoom,
            Math.max(-85, Math.min(85, b + ((e.clientY - y) * 0.3) / zoom)),
          ]);
      }}
      onPointerCancel={() => (drag.current = [])}
      onPointerUp={(e) => {
        const [x, y] = drag.current;
        drag.current = [];
        if (Math.hypot(x - e.clientX, y - e.clientY) > 5) return;
        const b = e.currentTarget.getBoundingClientRect(),
          dist = ([, a, k]: [Code, number, number]) =>
            Math.hypot(e.clientX - b.left - a, e.clientY - b.top - k);
        const nearest = points.current.sort((a, b) => dist(a) - dist(b))[0];
        if (nearest && dist(nearest) < 28) choose(nearest[0]);
      }}
    />
  );
  if (mini) return <div className="orb">{globe}</div>;
  return (
    <>
      <div className="toolbar">
        <button
          aria-pressed={!flat}
          onClick={() => {
            mode(false);
            turn([51, 25]);
            scale(2.1);
          }}
        >
          {webgl ? "WebGL" : "Globe"}
        </button>
        <button
          aria-pressed={flat}
          onClick={() => {
            mode(true);
            turn([51, 25]);
            scale(5);
          }}
        >
          {t("2D map", "خريطة مسطحة")}
        </button>
        <small>
          {t(
            "National aggregates · grey indicates missing data",
            "قيم وطنية · الرمادي للبيانات المفقودة",
          )}
        </small>
      </div>
      <div className="grid atlasGrid">
        <section className="planet">
          <canvas
            ref={gpu}
            aria-hidden="true"
            style={{
              display: webgl && !flat ? "block" : "none",
              pointerEvents: "none",
            }}
          />
          {globe}
          <div className="orbitControls">
            {[
              [-1, Minus],
              [1, Plus],
              [0, RotateCcw],
              [2, Maximize],
            ].map(([n, Icon]: any) => (
              <button
                key={n}
                aria-label={
                  ["Zoom out", "Reset globe", "Zoom in", "Full screen"][n + 1]
                }
                onClick={() => {
                  if (n === 2)
                    ref.current?.parentElement?.requestFullscreen?.();
                  else if (!n) {
                    turn([51, 25]);
                    scale(1);
                  } else scale(Math.max(1, Math.min(12, zoom * 1.5 ** n)));
                }}
              >
                <Icon size={16} />
              </button>
            ))}
          </div>
          <div className="orbitLegend">
            {t(
              "Drag to rotate · Height scaled by square root",
              "اسحب للتدوير · الارتفاع حسب الجذر التربيعي",
            )}{" "}
            · {year}
          </div>
        </section>
        <section>
          <small className="eyebrow">
            {metric >= 5
              ? "ITU · UN SDG 9.c.1 · CC BY-NC-SA 3.0 IGO"
              : t("Observed · World Bank / ITU", "بيانات البنك الدولي")}
          </small>
          <h2>{name(code)}</h2>
          <select
            aria-label="Atlas indicator"
            value={metric}
            onChange={(e) => {
              set(+e.target.value);
              if (+e.target.value >= 5 && year > 2024) date(2024);
            }}
          >
            {[
              t("Mobile subscriptions", "اشتراكات الجوال"),
              t("Fixed broadband", "النطاق الثابت"),
              t("Mobile per 100", "الجوال لكل مئة"),
              t("Internet %", "الإنترنت ٪"),
              t("Population", "السكان"),
              ...[2, 3, 4, 5].map(
                (g) =>
                  g + "G · " + t("Population coverage %", "تغطية السكان ٪"),
              ),
            ].map((n, i) => (
              <option key={i} value={i}>
                {n}
              </option>
            ))}
          </select>
          {codes.map((c) => (
            <button
              key={c}
              className="marketPick"
              aria-pressed={c === code}
              onClick={() => choose(c)}
            >
              <Flag c={c} />
              {name(c)}
              <b className="end">
                {value(c) == null ? "—" : compact(value(c)!)}
              </b>
            </button>
          ))}
          <p>{networks[code].map((n) => n[0]).join(" · ")}</p>
          <a href="#operators">{t("Explore operators", "المشغلون")} ↗</a>
        </section>
      </div>
      <section className="row">
        <button onClick={() => start(!play)}>
          {play ? t("Pause", "توقف") : t("Play", "ابدأ")}
        </button>
        2000
        <input
          style={{ flex: 1 }}
          aria-label="Timeline"
          type="range"
          min={2000}
          max={2025}
          value={year}
          onChange={(e) => date(+e.target.value)}
        />
        <b>{year}</b>
      </section>
      <Geography code={code} pick={choose} year={year} date={date} />
    </>
  );
}
