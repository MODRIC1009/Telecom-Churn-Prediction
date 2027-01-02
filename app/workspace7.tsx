import { useEffect, useState } from "react";
import { Code, codes } from "../lib/catalog";
import { useT, Country } from "./common";
const choices = [
  "command",
  "economy",
  "graph",
  "stream",
  "placement",
  "world",
  "papers",
  "terrain",
  "strategy",
  "forecast",
  "predict",
  "drift",
  "policy",
  "privacy",
  "tests",
  "neural",
];
type Dock = { left: string; right: string; code: Code; ratio: number };
const initial: Dock = {
  left: "economy",
  right: "placement",
  code: "ARE",
  ratio: 50,
};
export default function Workspace() {
  const t = useT(),
    [dock, set] = useState(initial),
    [saved, store] = useState<Dock[]>([]),
    [focus, show] = useState(""),
    [drag, grab] = useState("");
  useEffect(() => {
    try {
      const a = JSON.parse(localStorage.getItem("gsDock") || "[]");
      if (Array.isArray(a))
        store(
          a
            .filter(
              (d) =>
                choices.includes(d.left) &&
                choices.includes(d.right) &&
                codes.includes(d.code) &&
                d.ratio >= 30 &&
                d.ratio <= 70,
            )
            .slice(0, 6),
        );
    } catch {}
  }, []);
  function swap() {
    set({ ...dock, left: dock.right, right: dock.left });
  }
  function save(a: Dock[]) {
    store(a);
    try {
      localStorage.setItem("gsDock", JSON.stringify(a));
    } catch {}
  }
  if (window.self !== window.top)
    return (
      <a target="_blank" rel="noreferrer" href="/#workspace">
        Open workspace ↗
      </a>
    );
  return (
    <>
      <section className="card">
        <div className="flex5">
          <Country
            code={dock.code}
            onChange={(code) => set({ ...dock, code })}
          />
          <button onClick={swap}>{t("Swap panes", "تبديل")}</button>
          <button onClick={() => save([dock, ...saved].slice(0, 6))}>
            {t("Save layout", "حفظ التخطيط")}
          </button>
          <input
            aria-label="Pane ratio"
            type="range"
            min={30}
            max={70}
            value={dock.ratio}
            onChange={(e) => set({ ...dock, ratio: +e.target.value })}
          />
        </div>
        <small>
          {t(
            "The market selector reloads both panels. Saved layouts include routes, market and widths only. Drag a header to swap panels.",
            "يُعيد اختيار البلد تحميل اللوحتين. يتم حفظ الصفحات والبلد والعرض فقط.",
          )}
        </small>
        <div className="flex5">
          {saved.map((s, i) => (
            <span key={i}>
              <button onClick={() => set(s)}>
                {s.code} · {s.left} + {s.right}
              </button>
              <button
                aria-label={"Remove " + i}
                onClick={() => save(saved.filter((_, k) => k !== i))}
              >
                ×
              </button>
            </span>
          ))}
        </div>
      </section>
      <div
        className="dock7"
        style={{
          gridTemplateColumns: focus
            ? "1fr"
            : dock.ratio + "fr " + (100 - dock.ratio) + "fr",
        }}
      >
        {(["left", "right"] as const).map((side) => {
          const url = "/#" + dock[side] + "?market=" + dock.code;
          return (
            <div key={side} hidden={!!focus && focus !== side}>
              <div
                className="flex5"
                draggable
                onDragStart={() => grab(side)}
                onDragEnd={() => grab("")}
                onDragOver={(e) => e.preventDefault()}
                onDrop={() => {
                  if (drag && drag !== side) swap();
                  grab("");
                }}
              >
                ⠿
                <select
                  aria-label={side}
                  value={dock[side]}
                  onChange={(e) => set({ ...dock, [side]: e.target.value })}
                >
                  {choices.map((k) => (
                    <option key={k}>{k}</option>
                  ))}
                </select>
                <button onClick={() => show(focus ? "" : side)}>
                  {focus ? t("Both", "كلاهما") : t("Focus", "تركيز")}
                </button>
                <a
                  target="_blank"
                  rel="noreferrer"
                  href={url}
                  aria-label={"Open " + side}
                >
                  ↗
                </a>
              </div>
              <iframe
                title={side + " panel"}
                key={url}
                src={url}
                onLoad={(e) =>
                  e.currentTarget.contentDocument?.documentElement.classList.add(
                    "embedded7",
                  )
                }
              />
            </div>
          );
        })}
      </div>
    </>
  );
}
