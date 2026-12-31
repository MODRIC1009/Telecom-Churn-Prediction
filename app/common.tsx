import { createContext, useContext, useState } from "react";
import { codes, Code, markets } from "../lib/catalog";
import data from "../lib/market.json";
export const Language = createContext(false);
export function useT() {
  const ar = useContext(Language);
  return (en: string, arabic: string) => (ar ? arabic : en);
}
export const num = (v: number) =>
  v.toLocaleString("en-US", { maximumFractionDigits: 2 });
export const pct = (p: number) => (100 * p).toFixed(1) + "%";
export function compact(n: number) {
  return Math.abs(n) >= 1e6
    ? (n / 1e6).toFixed(2) + "M"
    : Math.abs(n) > 9999
      ? (n / 1000).toFixed(1) + "K"
      : num(n);
}
export const panel = data.panel as unknown as Record<
  Code,
  Record<number, (number | null)[]>
>;
export function Flag({ c }: { c: Code }) {
  return <i className={"flag " + c} aria-hidden />;
}
export function Country({
  code,
  onChange,
}: {
  code: Code;
  onChange: (code: Code) => void;
}) {
  const t = useT();
  return (
    <select
      aria-label={t("Market", "السوق")}
      value={code}
      onChange={(e) => onChange(e.target.value as Code)}
    >
      {codes.map((c) => (
        <option value={c} key={c}>
          {t(markets[c][0], markets[c][1])}
        </option>
      ))}
    </select>
  );
}
export function download(name: string, data: string | Blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    typeof data === "string"
      ? new Blob([data], { type: "text/csv;charset=utf-8" })
      : data,
  );
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
export function Metric({
  title,
  value,
  note,
}: {
  title: string;
  value: string;
  note?: string;
}) {
  return (
    <section>
      <small>{title}</small>
      <h2 dir="ltr">{value}</h2>
      {note && <small>{note}</small>}
    </section>
  );
}
export function Field({
  title,
  value,
  set,
  min = 0,
  max = 1000000,
  step = 1,
}: {
  title: string;
  value: number;
  set: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
}) {
  const [draft, edit] = useState<string | null>(null);
  return (
    <label>
      {title}
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={draft ?? value}
        onChange={(e) => {
          edit(e.target.value);
          if (e.target.value && e.target.validity.valid) set(+e.target.value);
        }}
        onBlur={() => edit(null)}
      />
    </label>
  );
}
export function Line({
  a,
  color = "#117dff",
  start = 0,
  mini = false,
}: {
  a: number[];
  color?: string;
  start?: number;
  mini?: boolean;
}) {
  const [hover, set] = useState<number | null>(null);
  const w = mini ? 100 : 460,
    h = mini ? 38 : 195,
    l = mini ? 1 : 51,
    r = mini ? 99 : 437,
    top = mini ? 4 : 16,
    b = mini ? 36 : 164;
  const lo = Math.min(...a),
    hi = Math.max(...a),
    range = hi - lo || 1;
  const x = (i: number) => l + ((r - l) * i) / Math.max(1, a.length - 1),
    y = (n: number) => b - ((n - lo) * (b - top)) / range;
  const path = a.map((v, i) => (i ? "L" : "M") + x(i) + "," + y(v)).join("");
  const id = "fill" + color.slice(1) + (mini ? "mini" : "full") + start;
  const i = hover === null ? a.length - 1 : Math.min(a.length - 1, hover);
  return (
    <svg
      direction="ltr"
      className={mini ? "spark" : "trend"}
      viewBox={"0 0 " + w + " " + h}
      aria-hidden={mini}
      role={mini ? undefined : "img"}
      aria-label={
        mini ? undefined : a.map((v, i) => start + i + " " + num(v)).join(", ")
      }
      onPointerLeave={() => set(null)}
      onPointerMove={(e) => {
        if (mini) return;
        const rect = e.currentTarget.getBoundingClientRect();
        set(
          Math.max(
            0,
            Math.round(
              ((((e.clientX - rect.left) * w) / rect.width - l) *
                (a.length - 1)) /
                (r - l),
            ),
          ),
        );
      }}
    >
      <defs>
        <linearGradient x1="0" y1="0" x2="0" y2="1" id={id}>
          <stop stopColor={color} stopOpacity=".25" />
          <stop offset="1" stopColor={color} stopOpacity=".015" />
        </linearGradient>
      </defs>
      {!mini &&
        [0, 1, 2, 3, 4].map((j) => (
          <g key={j}>
            <path
              stroke="#dfe6f1"
              strokeDasharray="4 4"
              d={"M" + l + " " + (top + ((b - top) * j) / 4) + "H" + r}
            />
            <text x={l - 8} y={top + ((b - top) * j) / 4 + 4} textAnchor="end">
              {compact(hi - (range * j) / 4)}
            </text>
          </g>
        ))}
      <path
        fill={"url(#" + id + ")"}
        d={path + "L" + r + "," + b + "H" + l + "Z"}
      />
      <path
        d={path}
        stroke={color}
        fill="none"
        strokeWidth={mini ? 2 : 3}
        strokeLinejoin="round"
      />
      {!mini && (
        <>
          {a.map((v, j) => (
            <g key={j}>
              {(j % (a.length > 11 ? 5 : 2) === 0 || j === a.length - 1) && (
                <text x={x(j)} y={188} textAnchor="middle">
                  {start + j}
                </text>
              )}
            </g>
          ))}
          <circle
            cx={x(i)}
            cy={y(a[i])}
            r="5"
            fill={color}
            stroke="white"
            strokeWidth="2"
          />
          {hover !== null && (
            <g>
              <rect
                x={Math.min(320, x(i))}
                y={y(a[i]) + 8}
                width="131"
                height="24"
                rx="5"
                fill="#102741"
              />
              <text
                x={Math.min(320, x(i)) + 7}
                y={y(a[i]) + 24}
                style={{ fill: "white" }}
              >
                {start + i} · {num(a[i])}
              </text>
            </g>
          )}
        </>
      )}
    </svg>
  );
}
