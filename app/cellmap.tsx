import { useMemo, useState } from "react";
import {
  cellToBoundary,
  cellToLatLng,
  cellToParent,
  cellArea,
  UNITS,
} from "h3-js";
import { geoMercator, geoPath } from "d3-geo";
import { feature } from "topojson-client";
import world from "world-atlas/countries-110m.json";
import cells from "../lib/cells.json";
import { Code } from "../lib/catalog";
import { num, useT, download } from "./common";
import { Stats, Slider } from "./five";
const land = feature(
  world as any,
  world.objects.countries as any,
) as unknown as GeoJSON.FeatureCollection;
const brands: Record<Code, Record<string, string>> = {
  ARE: { 2: "e&", 3: "du" },
  SAU: { 1: "stc", 3: "Mobily", 4: "Zain" },
  KWT: { 2: "Zain", 3: "Ooredoo", 4: "stc" },
  OMN: { 2: "Omantel", 3: "Ooredoo" },
  BHR: { 1: "Batelco", 2: "Zain", 4: "stc" },
  QAT: { 1: "Ooredoo", 2: "Vodafone" },
};
export default function Cellmap({ code }: { code: Code }) {
  const t = useT(),
    [op, setOp] = useState(""),
    [tech, setTech] = useState(""),
    [resolution, setRes] = useState(5),
    [active, select] = useState(""),
    [zoom, setZoom] = useState(1),
    [cost, budget] = useState(10);
  const { bins, ops, radios } = useMemo(() => {
    const groups = new Map<string, number>(),
      ops = new Set<string>(),
      radios = new Set<string>();
    for (const [h, counts] of Object.entries(
      cells[code] as Record<string, Record<string, number>>,
    )) {
      for (const [k, n] of Object.entries(counts)) {
        const [network, radio] = k.split("-");
        ops.add(network);
        radios.add(radio);
        if ((op && network !== op) || (tech && tech !== radio)) continue;
        const key = cellToParent(h, resolution);
        groups.set(key, (groups.get(key) || 0) + n);
      }
    }
    return {
      bins: [...groups]
        .map(([id, n]) => {
          const [y, x] = cellToLatLng(id);
          return { id, n, x, y, density: n / cellArea(id, UNITS.km2) };
        })
        .sort((a, b) => b.n - a.n),
      ops: [...ops],
      radios: [...radios],
    };
  }, [code, op, tech, resolution]);
  const current = bins.find((b) => b.id === active) || bins[0],
    total = bins.reduce((a, b) => a + b.n, 0);
  const geo = useMemo(() => {
    if (!current) return null;
    const projection = geoMercator().fitExtent(
      [
        [28, 28],
        [792, 392],
      ],
      {
        type: "MultiPoint",
        coordinates: bins.flatMap((b) => cellToBoundary(b.id, true)),
      } as GeoJSON.MultiPoint,
    );
    if (zoom > 1)
      projection
        .center([current.x, current.y])
        .translate([410, 210])
        .scale(projection.scale() * zoom);
    projection.clipExtent([
      [0, 0],
      [820, 420],
    ]);
    const path = geoPath(projection)(land);
    const shapes = bins.map((b) => ({
      id: b.id,
      n: b.n,
      points: cellToBoundary(b.id, true)
        .map((v) =>
          projection(v as [number, number])!
            .map((x) => x.toFixed(1))
            .join(","),
        )
        .join(" "),
    }));
    return { path, shapes };
  }, [bins, zoom, zoom > 1 ? current?.id : null]);
  return (
    <>
      <section className="card">
        <span className="pill5">OpenCellID · 02 / 2021</span>
        <h2>{t("Where cells were recorded", "مواقع رصد الخلايا")}</h2>
        <div className="controls5">
          <select
            aria-label="Network"
            value={op}
            onChange={(e) => setOp(e.target.value)}
          >
            <option value="">{t("All networks", "كل الشبكات")}</option>
            {ops.map((o) => (
              <option key={o} value={o}>
                {brands[code][o] || "MNC"} · {o}
              </option>
            ))}
          </select>
          <select
            aria-label="Radio"
            value={tech}
            onChange={(e) => setTech(e.target.value)}
          >
            <option value="">{t("All radio types", "كل التقنيات")}</option>
            {radios.map((r) => (
              <option key={r}>{r}</option>
            ))}
          </select>
          <select
            aria-label="Resolution"
            value={resolution}
            onChange={(e) => setRes(+e.target.value)}
          >
            {[4, 5, 6].map((r, i) => (
              <option value={r} key={r}>
                H3 · {r} / ~{[1770, 253, 36][i]} km²
              </option>
            ))}
          </select>
        </div>
        <Stats
          values={[
            [t("Cell records", "سجلات الخلايا"), num(total)],
            [t("Occupied areas", "المناطق المرصودة"), num(bins.length)],
            [
              t("Top 10% share", "حصة أعلى ١٠٪"),
              total
                ? (
                    (bins
                      .slice(0, Math.ceil(bins.length * 0.1))
                      .reduce((a, b) => a + b.n, 0) *
                      100) /
                    total
                  ).toFixed(1) + "%"
                : "—",
            ],
          ]}
        />
        {geo && current ? (
          <>
            <svg
              className="map5"
              viewBox="0 0 820 420"
              role="img"
              aria-label="Historical OpenCellID hexagons"
            >
              <path
                d={geo.path || ""}
                fill="#244765"
                stroke="#6084a2"
                strokeWidth=".8"
              />
              {geo.shapes.map((b) => (
                <polygon
                  key={b.id}
                  points={b.points}
                  fill={current.id === b.id ? "#ffc064" : "#49efda"}
                  fillOpacity={
                    current.id === b.id
                      ? 1
                      : 0.18 + (0.82 * Math.log1p(b.n)) / Math.log1p(bins[0].n)
                  }
                  onClick={() => select(b.id)}
                  style={{ cursor: "pointer" }}
                >
                  <title>
                    {b.id} · {num(b.n)}
                  </title>
                </polygon>
              ))}
            </svg>
            <div className="flex5">
              <button onClick={() => setZoom(Math.max(1, zoom / 2))}>−</button>
              {zoom}×
              <button onClick={() => setZoom(Math.min(16, zoom * 2))}>+</button>
              <select
                aria-label="Selected hexagon"
                value={current.id}
                onChange={(e) => select(e.target.value)}
              >
                {bins.map((b) => (
                  <option value={b.id} key={b.id}>
                    {b.id} · {b.n}
                  </option>
                ))}
              </select>
            </div>
            <p>
              {t("Amber selection", "التحديد الذهبي")} · {current.y.toFixed(2)},{" "}
              {current.x.toFixed(2)} · {num(current.n)} {t("records", "سجلاً")} ·{" "}
              {num(current.density)} / km²
            </p>
            <small>
              {t(
                "Brighter teal means more observations on a logarithmic scale. These approximate cell records are not unique towers, signal measurements or current coverage. Blank areas have no matching observations. No NR records in this snapshot.",
                "يعني اللون الفيروزي الأكثر سطوعاً سجلات أكثر بمقياس لوغاريتمي. هذه أرصاد تقريبية وليست أبراجاً فريدة أو قياسات للإشارة. لا تتوفر بيانات الجيل الخامس في هذه اللقطة.",
              )}
            </small>
            <div className="flex5">
              <Slider
                label={t("Survey budget in zones", "عدد مناطق المسح")}
                v={Math.min(cost, bins.length)}
                set={budget}
                max={Math.min(100, bins.length)}
                min={1}
              />
              <button
                onClick={() =>
                  download(
                    "survey-" + code + ".csv",
                    [
                      "H3,records,records_per_km2,source,license",
                      ...bins
                        .slice(-cost)
                        .map((b) =>
                          [
                            b.id,
                            b.n,
                            b.density,
                            "OpenCellID",
                            "https://creativecommons.org/licenses/by-sa/4.0/",
                          ].join(","),
                        ),
                    ].join("\n"),
                  )
                }
              >
                {t("Export sparse zones", "تصدير المناطق قليلة الرصد")}
              </button>
            </div>
            <small>
              {t(
                "Prioritize the least observed occupied zones for verification. Sparse sampling alone cannot justify network investment.",
                "الأولوية للتحقق من المناطق الأقل رصداً. قلة البيانات وحدها لا تبرر الاستثمار.",
              )}
            </small>
          </>
        ) : (
          <p>{t("No records for this combination", "لا توجد سجلات")}</p>
        )}
        <p>
          <a href="https://opencellid.org/">OpenCellID</a> ·{" "}
          <a href="https://clickhouse.com/docs/getting-started/example-datasets/cell-towers">
            ClickHouse
          </a>{" "}
          · {t("Rounded and aggregated", "تقريب وتجميع")} ·{" "}
          <a href="https://creativecommons.org/licenses/by-sa/4.0/">
            CC BY-SA 4.0
          </a>
        </p>
      </section>
    </>
  );
}
