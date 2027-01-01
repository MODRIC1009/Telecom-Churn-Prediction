import { useState } from "react";
import { Code, codes, markets } from "../lib/catalog";
import { useT, num, compact, panel, download, pct } from "./common";
import study from "../lib/frontier.json";
import Papa from "papaparse";
const paints = [
  "#347ff5",
  "#13b9ae",
  "#af70e5",
  "#d08738",
  "#dd597f",
  "#6b95ae",
];
export function Geography({
  code,
  pick,
  year,
  date,
}: {
  code: Code;
  pick: (c: Code) => void;
  year: number;
  date: (y: number) => void;
}) {
  const t = useT(),
    [view, set] = useState(0),
    [metric, change] = useState(0),
    labels = [
      t("Mobile", "الجوال"),
      t("Broadband", "الثابت"),
      t("Per 100", "لكل مئة"),
      t("Internet %", "الإنترنت ٪"),
      t("Population", "السكان"),
    ];
  const scale = (j: number) =>
      Math.max(1, ...codes.map((c) => Number(panel[c][year][j]))),
    rank = codes
      .slice()
      .sort(
        (a, b) =>
          Number(panel[b][year][metric]) - Number(panel[a][year][metric]),
      );
  const years = Array.from({ length: 26 }, (_, i) => 2000 + i),
    max = Math.max(
      ...codes.flatMap((c) => years.map((y) => Number(panel[c][y][metric]))),
    );
  const axes = [0, 1, 2, 3, 4],
    point = (i: number, v: number) => [
      330 + 122 * v * Math.sin((i * 2 * Math.PI) / 5),
      164 - 122 * v * Math.cos((i * 2 * Math.PI) / 5),
    ];
  const modes = [
    t("Timeline", "التسلسل"),
    t("Ranking", "الترتيب"),
    t("Radar", "رادار"),
    t("Parallel", "متواز"),
    t("Scatter", "انتشار"),
    t("Composition", "تركيب"),
  ];
  const ordered = [...codes.filter((c) => c !== code), code];
  return (
    <div className="studio3">
      <section>
        <div className="toolbar">
          <h3>
            {t("Compare six markets", "مقارنة الأسواق الستة")} · {year}
          </h3>
          <button
            className="end"
            onClick={() =>
              download(
                "market-matrix.csv",
                Papa.unparse(
                  codes.flatMap((c) =>
                    years.map((y) => ({
                      country: c,
                      year: y,
                      mobile: panel[c][y][0],
                      broadband: panel[c][y][1],
                      per100: panel[c][y][2],
                      internet: panel[c][y][3],
                      population: panel[c][y][4],
                    })),
                  ),
                ),
              )
            }
          >
            {t("Export matrix", "تصدير المصفوفة")}
          </button>
        </div>
        <div className="toolbar">
          {modes.map((m, i) => (
            <button key={m} onClick={() => set(i)} aria-pressed={view === i}>
              {m}
            </button>
          ))}
          {view <= 1 && (
            <select
              aria-label="Chart series"
              value={metric}
              onChange={(e) => change(+e.target.value)}
            >
              {labels.map((n, i) => (
                <option key={n} value={i}>
                  {n}
                </option>
              ))}
            </select>
          )}
        </div>
        <div className="toolbar">
          {codes.map((c, i) => (
            <button key={c} aria-pressed={c === code} onClick={() => pick(c)}>
              <span
                style={{
                  width: 12,
                  height: 12,
                  borderRadius: 8,
                  background: paints[i],
                }}
              />
              {c}
            </button>
          ))}
        </div>
        {view === 0 ? (
          <div className="scroll3">
            <table dir="ltr">
              <thead>
                <tr>
                  <th>{labels[metric]}</th>
                  {years.map((y) => (
                    <th key={y}>{y}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {codes.map((c) => (
                  <tr key={c}>
                    <td>{c}</td>
                    {years.map((y) => {
                      const n = panel[c][y][metric];
                      return (
                        <td key={y} style={{ padding: 1 }}>
                          <button
                            title={
                              c + " · " + y + " · " + (n == null ? "—" : num(n))
                            }
                            style={{
                              fontSize: 11,
                              width: "100%",
                              padding: 9,
                              background:
                                n == null
                                  ? "#9b9b9b2c"
                                  : "rgba(11,157,195," +
                                    (0.08 + 0.52 * Math.sqrt(n / max)) +
                                    ")",
                              outline:
                                c === code && y === year
                                  ? "2px solid var(--blue)"
                                  : undefined,
                            }}
                            onClick={() => {
                              pick(c);
                              date(y);
                            }}
                          >
                            {n == null ? "—" : compact(n)}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <svg
            viewBox="0 0 660 340"
            className="visual"
            direction="ltr"
            role="img"
            aria-label={modes[view]}
          >
            {view === 1 &&
              codes.map((c, i) => {
                const n = panel[c][year][metric];
                return (
                  <g
                    key={c}
                    style={{
                      transform:
                        "translate(0," + (rank.indexOf(c) * 53 + 16) + "px)",
                      transition: "transform .6s",
                    }}
                    onClick={() => pick(c)}
                  >
                    <text x={0} y={20} fill="currentColor">
                      {c}
                    </text>
                    <rect
                      rx="6"
                      x="60"
                      width={(460 * Number(n)) / scale(metric)}
                      height="29"
                      fill={paints[i]}
                    />
                    <text x={540} y={20} fill="currentColor">
                      {n == null ? "—" : compact(n)}
                    </text>
                  </g>
                );
              })}
            {view === 2 &&
              [0.25, 0.5, 0.75, 1].map((k) => (
                <polygon
                  key={k}
                  points={axes.map((i) => point(i, k).join(",")).join(" ")}
                  fill="none"
                  stroke="#809abc77"
                />
              ))}
            {(view === 2 || view === 3) &&
              axes.map((i) => {
                const [x, y] = view === 2 ? point(i, 1.22) : [65 + i * 132, 27];
                return (
                  <g key={i}>
                    {view === 3 && (
                      <line x1={x} x2={x} y1="49" y2="310" stroke="#7898ac" />
                    )}
                    <text x={x} y={y} textAnchor="middle" fill="currentColor">
                      {labels[i]}
                    </text>
                  </g>
                );
              })}
            {(view === 2 || view === 3) &&
              ordered
                .filter((c) => panel[c][year].every((v) => v != null))
                .map((c) => {
                  const Tag = view === 2 ? "polygon" : "polyline";
                  return (
                    <Tag
                      key={c}
                      points={axes
                        .map((i) => {
                          const q = Number(panel[c][year][i]) / scale(i);
                          return (
                            view === 2
                              ? point(i, q)
                              : [65 + i * 132, 310 - 261 * q]
                          ).join(",");
                        })
                        .join(" ")}
                      fill={
                        view === 2 && code === c
                          ? paints[codes.indexOf(c)] + "33"
                          : "none"
                      }
                      stroke={paints[codes.indexOf(c)]}
                      opacity={code === c ? 1 : 0.5}
                      strokeWidth={code === c ? 4 : 2}
                      onClick={() => pick(c)}
                    >
                      <title>{c}</title>
                    </Tag>
                  );
                })}
            {view === 4 && (
              <>
                <path d="M48 25V291H630" fill="none" stroke="currentColor" />
                <text x={58} y={20} fill="currentColor">
                  {labels[3]} ↑
                </text>
                <text x={450} y={330} fill="currentColor">
                  {labels[2]} →
                </text>
                {ordered.map((c) => {
                  const [, , x, y, n] = panel[c][year];
                  return x != null && y != null ? (
                    <circle
                      key={c}
                      cx={75 + (510 * x) / scale(2)}
                      cy={265 - y * 2.1}
                      r={7 + 25 * Math.sqrt(Number(n) / scale(4))}
                      fill={paints[codes.indexOf(c)]}
                      fillOpacity={0.75}
                      stroke={c === code ? "currentColor" : "none"}
                      onClick={() => pick(c)}
                    >
                      <title>
                        {c} · {num(x)} / {num(y)}%
                      </title>
                    </circle>
                  ) : null;
                })}
              </>
            )}
            {view === 5 &&
              [0, 4].map((k, i) => {
                const total = codes.reduce(
                  (s, c) => s + Number(panel[c][year][k]),
                  0,
                );
                let x = 10;
                return (
                  <g key={k} transform={"translate(0," + (i * 155 + 10) + ")"}>
                    <text x={12} y={22} fill="currentColor">
                      {labels[k]}
                    </text>
                    {codes.map((c, j) => {
                      const v = Number(panel[c][year][k]) / total,
                        w = 640 * v;
                      x += w;
                      return (
                        <rect
                          key={c}
                          x={x - w}
                          y={38}
                          height={90}
                          width={w}
                          fill={paints[j]}
                          onClick={() => pick(c)}
                        >
                          <title>
                            {c} · {pct(v)}
                          </title>
                        </rect>
                      );
                    })}
                  </g>
                );
              })}
          </svg>
        )}
        <p>
          {view === 0
            ? t(
                "Select a cell to change the globe year and market. Grey indicates missing values.",
                "اختر خلية لتغيير السنة والسوق. الرمادي للبيانات المفقودة.",
              )
            : view === 2 || view === 3
              ? t(
                  "Each axis scales to its annual GCC maximum. Incomplete records are omitted.",
                  "المحاور نسبة إلى أكبر قيمة سنوية. تستبعد السجلات غير المكتملة.",
                )
              : view === 4
                ? t(
                    "Radius scales with the square root of population.",
                    "نصف القطر حسب الجذر التربيعي للسكان.",
                  )
                : t(
                    "Use the timeline above to animate the chart.",
                    "شغّل التسلسل الزمني لتحريك الرسم.",
                  )}
        </p>
        <div className="scroll3">
          <table>
            <thead>
              <tr>
                <th>{year}</th>
                {labels.map((l) => (
                  <th key={l}>{l}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {codes.map((c) => (
                <tr key={c}>
                  <td>{t(markets[c][0], markets[c][1])}</td>
                  {panel[c][year].map((v, j) => (
                    <td key={j}>{v == null ? "—" : num(v)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

export function RiskCurves() {
  const t = useT(),
    [id, set] = useState(0),
    r = study.table[id],
    sum = (a: number[]) => a.reduce((s, v) => s + v, 0),
    gain = r.bins.map((_, i) => [
      30 + (550 * sum(r.bins.slice(99 - i))) / study.n,
      220 - (190 * sum(r.events.slice(99 - i))) / study.events,
    ]);
  return (
    <section>
      <h3>
        {t(
          "Cumulative capture and score distributions",
          "الالتقاط التراكمي وتوزيع الدرجات",
        )}
      </h3>
      <div className="toolbar">
        <select
          aria-label="Gain model"
          value={id}
          onChange={(e) => set(+e.target.value)}
        >
          {study.table.map((m, i) => (
            <option key={m.name} value={i}>
              {m.name}
            </option>
          ))}
        </select>
      </div>
      <svg viewBox="0 0 620 260" className="visual" direction="ltr">
        <path d="M30 220L580 30" stroke="#92a5ba" strokeDasharray="6 3" />
        <polyline
          points={"30,220 " + gain.map((p) => p.join(",")).join(" ")}
          fill="none"
          stroke="#3788ed"
          strokeWidth="3"
        />
        <text x={32} y={20} fill="currentColor">
          {t("Events captured", "الأحداث")} ↑
        </text>
        <text x={300} y={250} fill="currentColor">
          {t("Share contacted", "نسبة التواصل")} → 100%
        </text>
      </svg>
      <svg className="visual" viewBox="0 0 620 364" direction="ltr">
        {study.table.map((m, j) => (
          <g
            key={m.name}
            transform={"translate(0," + (j * 43 + 40) + ")"}
            onClick={() => set(j)}
          >
            <text x="0" y="0" fill="currentColor" fontSize="13">
              {m.name}
            </text>
            <polygon
              points={
                "145,0 " +
                m.bins
                  .map((b, k) =>
                    [145 + 4.6 * k, (-36 * b) / Math.max(...m.bins)].join(","),
                  )
                  .join(" ") +
                " 605,0"
              }
              fill={id === j ? "#0ebfa5" : "#4e8cde"}
            />
          </g>
        ))}
        <text x="145" y="360" fill="currentColor">
          0%
        </text>
        <text x="565" y="360" fill="currentColor">
          100%
        </text>
      </svg>
      <small>
        {t(
          "Dashed line is random contact. Each density scales to its own peak across 100 probability bins.",
          "الخط المتقطع تواصل عشوائي. يُقاس كل توزيع نسبة إلى أعلى تكرار عبر مئة فئة.",
        )}
      </small>
    </section>
  );
}
