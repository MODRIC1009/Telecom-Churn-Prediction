import { active10, record10 } from "../lib/case10";
import { useEffect, useRef, useState } from "react";
import { Code, codes } from "../lib/catalog";
import { useT, Country, download } from "./common";
import { choices, initial95, Layout95, readLayout95 } from "../lib/studio95";
import { GripVertical, Link2, Undo2, Redo2 } from "lucide-react";

function firstLayout() {
  const saved = active10();
  if (saved) return saved.workspace;
  const p = new URLSearchParams(location.hash.split("?")[1]),
    market = p.get("market") as Code;
  return {
    ...initial95,
    code: codes.includes(market) ? market : initial95.code,
    left: p.get("view") === "arena" ? "arena" : initial95.left,
  };
}
export default function Workspace() {
  const t = useT(),
    [dock, put] = useState(firstLayout),
    [saved, store] = useState<Layout95[]>([]),
    [focus, show] = useState(""),
    [drag, grab] = useState(""),
    [past, back] = useState<Layout95[]>([]),
    [future, next] = useState<Layout95[]>([]),
    [notice, notify] = useState(""),
    [wide, present] = useState(false);
  useEffect(() => record10("workspace", dock), [dock]);
  const exit = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    try {
      const raw = JSON.parse(localStorage.getItem("gsDock") || "[]");
      if (Array.isArray(raw))
        store(
          raw
            .flatMap((x) => {
              try {
                return [readLayout95(x, true)];
              } catch {
                return [];
              }
            })
            .slice(0, 6),
        );
    } catch {}
  }, []);
  function edit(v: Layout95) {
    back([...past, dock].slice(-30));
    next([]);
    put(v);
    notify("");
  }
  function undo() {
    if (!past.length) return;
    next([dock, ...future]);
    put(past[past.length - 1]);
    back(past.slice(0, -1));
    notify("");
  }
  function redo() {
    if (!future.length) return;
    back([...past, dock]);
    put(future[0]);
    next(future.slice(1));
    notify("");
  }
  function swap() {
    edit({
      ...dock,
      left: dock.right,
      right: dock.left,
      ...(!dock.linked ? { code: dock.other, other: dock.code } : {}),
    });
  }
  function save(xs: Layout95[]) {
    store(xs);
    try {
      localStorage.setItem("gsDock", JSON.stringify(xs));
      notify(t("Layouts saved locally", "تم الحفظ محلياً"));
    } catch {
      notify(
        t(
          "Device storage unavailable. Session only.",
          "التخزين غير متاح. حفظ مؤقت.",
        ),
      );
    }
  }
  function exportLayout() {
    download(
      "GulfSignal-layout.json",
      new Blob([JSON.stringify(dock, null, 2)], { type: "application/json" }),
    );
  }
  async function load(file?: File) {
    if (!file) return;
    try {
      if (file.size > 4096) throw Error();
      const layout = readLayout95(JSON.parse(await file.text()));
      edit(layout);
      show("");
      notify(t("Layout imported", "تم استيراد التخطيط"));
    } catch {
      notify(
        t(
          "Invalid layout. Current panels unchanged.",
          "تخطيط غير صالح. لم تتغير اللوحات.",
        ),
      );
    }
  }
  useEffect(() => {
    const command = (e: Event) => {
      const a = (e as CustomEvent).detail;
      if (a === "swap") swap();
      if (a === "undo") undo();
      if (a === "export") exportLayout();
      if (a === "present") present(!wide);
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") present(false);
    };
    window.addEventListener("action95", command);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("action95", command);
      window.removeEventListener("keydown", key);
    };
  });
  useEffect(() => {
    if (!wide) return;
    const button = exit.current;
    button?.focus();
    const desktop = button?.closest(".studio95");
    const hidden: HTMLElement[] = [];
    let node = desktop;
    while (node?.parentElement && node !== document.body) {
      for (const child of Array.from(node.parentElement.children)) {
        if (child !== node && child instanceof HTMLElement && !child.inert) {
          child.inert = true;
          hidden.push(child);
        }
      }
      node = node.parentElement;
    }
    function receive(e: MessageEvent) {
      if (
        e.origin === location.origin &&
        e.data === "gs-exit-95" &&
        Array.from(desktop?.querySelectorAll("iframe") ?? []).some(
          (frame) => frame.contentWindow === e.source,
        )
      )
        present(false);
    }
    window.addEventListener("message", receive);
    return () => {
      hidden.forEach((el) => (el.inert = false));
      window.removeEventListener("message", receive);
      button?.focus();
    };
  }, [wide]);
  if (window.self !== window.top)
    return (
      <a target="_blank" rel="noreferrer" href="/#workspace">
        Open workspace ↗
      </a>
    );
  return (
    <div className="studio95" data-show={wide}>
      <section className="card">
        <div className="bar95">
          <Country
            code={dock.code}
            onChange={(code) => edit({ ...dock, code })}
          />
          <button
            aria-pressed={dock.linked}
            onClick={() => edit({ ...dock, linked: !dock.linked })}
          >
            <Link2 size={15} />
            {t("Link markets", "ربط الأسواق")}
          </button>
          {!dock.linked && (
            <label>
              {t("Right market", "السوق الأيمن")}{" "}
              <select
                aria-label={t("Right market", "السوق الأيمن")}
                value={dock.other}
                onChange={(e) =>
                  edit({ ...dock, other: e.target.value as Code })
                }
              >
                {codes.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            </label>
          )}
          <button onClick={swap}>{t("Swap panes", "تبديل")}</button>
          <button ref={exit} aria-pressed={wide} onClick={() => present(!wide)}>
            {wide
              ? t("Exit presentation", "إنهاء العرض")
              : t("Present layout", "عرض التخطيط")}
          </button>
        </div>
        {!wide && (
          <>
            <div className="bar95">
              <button disabled={!past.length} onClick={undo}>
                <Undo2 size={15} />
                {t("Undo layout", "تراجع")}
              </button>
              <button disabled={!future.length} onClick={redo}>
                <Redo2 size={15} />
                {t("Redo layout", "إعادة")}
              </button>
              <button
                onClick={() => {
                  edit(initial95);
                  show("");
                }}
              >
                {t("Reset layout", "إعادة التخطيط")}
              </button>
              <button onClick={() => save([dock, ...saved].slice(0, 6))}>
                {t("Save layout", "حفظ التخطيط")}
              </button>
              <button onClick={exportLayout}>
                {t("Export layout", "تصدير التخطيط")}
              </button>
              <label>
                {t("Import layout", "استيراد التخطيط")}
                <input
                  type="file"
                  accept=".json"
                  aria-label={t("Import layout", "استيراد التخطيط")}
                  onChange={(e) => {
                    load(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
              </label>
            </div>
            <div className="pair95">
              <label>
                {t("First pane width", "عرض اللوحة الأولى")} · {dock.ratio}%
                <input
                  aria-label="Pane ratio"
                  type="range"
                  min={30}
                  max={70}
                  value={dock.ratio}
                  onChange={(e) => edit({ ...dock, ratio: +e.target.value })}
                />
              </label>
              <label>
                {t("Pane height", "ارتفاع اللوحة")} · {dock.height} vh
                <input
                  aria-label="Pane height"
                  type="range"
                  min={45}
                  max={100}
                  value={dock.height}
                  onChange={(e) => edit({ ...dock, height: +e.target.value })}
                />
              </label>
            </div>
            <p>
              {t(
                "Drag a header or use the swap button. Use arrow keys on the sliders. Linked selectors set the starting market on compatible panels. Market and view changes reload affected panels. Layouts save settings only.",
                "اسحب العنوان أو استخدم التبديل وأسهم لوحة المفاتيح. الربط يختار السوق الأولي للوحات المتوافقة. تغييره يعيد تحميل اللوحة. تحفظ الإعدادات فقط.",
              )}
            </p>
            <div className="bar95">
              {saved.map((s, i) => (
                <span key={i}>
                  <button
                    onClick={() => {
                      edit(s);
                      show("");
                    }}
                  >
                    {s.code} · {s.left} + {s.right} {!s.linked && s.other}
                  </button>
                  <button
                    aria-label={t("Remove", "حذف") + " " + (i + 1)}
                    onClick={() => save(saved.filter((_, k) => k !== i))}
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
            <span role="status">{notice}</span>
          </>
        )}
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
          const market =
            side === "left" || dock.linked ? dock.code : dock.other;
          const url =
            "/#" +
            dock[side] +
            "?market=" +
            market +
            (active10() ? "&case=10" : "");
          return (
            <div key={side} hidden={!!focus && focus !== side}>
              <div
                className="bar95"
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData("text/plain", side);
                  grab(side);
                }}
                onDragEnd={() => grab("")}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  if (drag && drag !== side) swap();
                  grab("");
                }}
              >
                <GripVertical size={16} />
                <select
                  aria-label={side}
                  value={dock[side]}
                  onChange={(e) => edit({ ...dock, [side]: e.target.value })}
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
                style={{ height: wide ? "76vh" : dock.height + "vh" }}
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
    </div>
  );
}
