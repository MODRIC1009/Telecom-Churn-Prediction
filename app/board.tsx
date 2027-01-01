"use client";
import { useState, useEffect } from "react";
import { useT, panel, compact } from "./common";
import { Code, codes } from "../lib/catalog";
import { MoveLeft, MoveRight, MoveDiagonal2, X } from "lucide-react";
type Tile = { code: Code; k: number; wide: boolean };
export function Board({
  code,
  metric,
  year,
  labels,
}: {
  code: Code;
  metric: number;
  year: number;
  labels: string[];
}) {
  const t = useT(),
    [tiles, set] = useState<Tile[]>([]),
    [drag, move] = useState(-1),
    [title, name] = useState(""),
    [saved, update] = useState<{ name: string; tiles: Tile[] }[]>([]);
  useEffect(() => {
    try {
      const a = JSON.parse(localStorage.getItem("gsLayouts") || "[]");
      if (Array.isArray(a))
        update(
          a
            .filter(
              (o) =>
                typeof o.name === "string" &&
                Array.isArray(o.tiles) &&
                o.tiles.every(
                  (r: Tile) =>
                    codes.includes(r.code) &&
                    Number.isInteger(r.k) &&
                    r.k >= 0 &&
                    r.k < 5,
                ),
            )
            .slice(0, 12),
        );
    } catch {}
  }, []);
  function persist(a: typeof saved) {
    update(a);
    try {
      localStorage.setItem("gsLayouts", JSON.stringify(a));
    } catch {}
  }
  useEffect(() => {
    try {
      const rows = JSON.parse(localStorage.getItem("gsBoard") || "[]");
      set(
        rows
          .filter(
            (o: Tile) =>
              codes.includes(o.code) &&
              Number.isInteger(o.k) &&
              o.k >= 0 &&
              o.k <= 4,
          )
          .slice(0, 12),
      );
    } catch {}
  }, []);
  function save(a: Tile[]) {
    set(a);
    try {
      localStorage.setItem("gsBoard", JSON.stringify(a));
    } catch {}
  }
  function swap(i: number, j: number) {
    if (i < 0 || j < 0 || i >= tiles.length || j >= tiles.length) return;
    const a = tiles.slice();
    a.splice(j, 0, ...a.splice(i, 1));
    save(a);
    move(-1);
  }
  return (
    <section>
      <div className="row">
        <h3>
          {t("My dashboard", "لوحتي")} · {year}
        </h3>
        <button
          className="end"
          disabled={
            tiles.length >= 12 ||
            tiles.some((o) => o.code === code && o.k === metric)
          }
          onClick={() => save([...tiles, { code, k: metric, wide: false }])}
        >
          + {code} · {labels[metric]}
        </button>
      </div>
      <p>
        {t(
          "Pin the selected indicator and outlook market. Drag to reorder. The year applies to every tile. Saved on this device.",
          "ثبّت المؤشر والسوق المختارين واسحب للترتيب. السنة موحدة والحفظ محلي.",
        )}
      </p>
      <div className="toolbar">
        <input
          aria-label={t("Layout name", "اسم التخطيط")}
          placeholder={t("Layout name", "اسم التخطيط")}
          maxLength={40}
          value={title}
          onChange={(e) => name(e.target.value)}
        />
        <button
          disabled={
            !title.trim() ||
            !tiles.length ||
            saved.some((r) => r.name === title.trim()) ||
            saved.length >= 12
          }
          onClick={() => {
            persist([...saved, { name: title.trim(), tiles }]);
            name("");
          }}
        >
          {t("Save layout", "حفظ التخطيط")}
        </button>
      </div>
      {saved.map((o) => (
        <div key={o.name} className="toolbar">
          <button onClick={() => save(o.tiles)}>{o.name}</button>
          <button onClick={() => persist(saved.filter((b) => b !== o))}>
            {t("Delete layout", "حذف التخطيط")}
          </button>
        </div>
      ))}
      <div className="grid two">
        {tiles.map(({ code: c, k, wide }, i) => {
          const series = Array.from(
              { length: 10 },
              (_, j) => panel[c][year - j]?.[k] ?? null,
            ).reverse(),
            max = Math.max(1, ...series.map((v) => v ?? 0));
          return (
            <div
              key={c + k}
              draggable
              onDragStart={() => move(i)}
              onDragEnd={() => move(-1)}
              onDragOver={(e) => e.preventDefault()}
              onDrop={() => swap(drag, i)}
              style={{
                gridColumn: wide ? "1 / -1" : undefined,
                padding: 14,
                borderRadius: 12,
                border: "1px solid var(--border)",
              }}
            >
              <small>
                {c} · {labels[k]}
              </small>
              <h2>{series[9] === null ? "—" : compact(series[9])}</h2>
              <div
                style={{
                  display: "flex",
                  alignItems: "end",
                  height: 55,
                  gap: 4,
                }}
              >
                {series.map((a, j) => (
                  <div
                    key={j}
                    title={
                      year - 9 + j + " · " + (a == null ? "—" : compact(a))
                    }
                    style={{
                      height: (100 * (a ?? 0)) / max + "%",
                      background: j === 9 ? "#13b7a3" : "#5785dc",
                      borderRadius: 3,
                      flex: 1,
                    }}
                  />
                ))}
              </div>
              <div className="toolbar">
                <button
                  disabled={!i}
                  aria-label="Move earlier"
                  onClick={() => swap(i, i - 1)}
                >
                  <MoveLeft size={14} />
                </button>
                <button
                  disabled={i === tiles.length - 1}
                  aria-label="Move later"
                  onClick={() => swap(i, i + 1)}
                >
                  <MoveRight size={14} />
                </button>
                <button
                  aria-label="Resize"
                  onClick={() =>
                    save(
                      tiles.map((o, j) =>
                        i === j ? { ...o, wide: !wide } : o,
                      ),
                    )
                  }
                >
                  <MoveDiagonal2 size={14} />
                </button>
                <button
                  aria-label="Remove"
                  onClick={() => save(tiles.filter((o, j) => i !== j))}
                >
                  <X size={14} />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
