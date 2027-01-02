import { active10, record10 } from "../lib/case10";
import { light10 } from "../lib/quality10";
import dynamic from "next/dynamic";
import { useEffect, useMemo, useRef, useState } from "react";
import { Code, codes } from "../lib/catalog";
import { colors, brand } from "../lib/engine7";
import {
  initial85,
  link85,
  read85,
  Scenario,
  field85,
  simulate85,
  plan85,
  shade85,
  cities85,
  bands,
  budgets,
} from "../lib/universe85";
import weather from "../lib/weather85.json";
import { Country, download, num, pct, useT } from "./common";
import { Slider, Stats } from "./five";
import { RotateCcw, Download, Bookmark } from "lucide-react";
const Sky = dynamic(() => import("./sky85"), { ssr: false });
const key = "gs-universe-85";
function saved(): string[] {
  try {
    const a = JSON.parse(localStorage.getItem(key) || "[]");
    return Array.isArray(a)
      ? a
          .filter(
            (x) =>
              typeof x === "string" &&
              x.startsWith("#universe?") &&
              x.length < 400 &&
              codes.includes(
                new URLSearchParams(x.split("?")[1]).get("market") as Code,
              ),
          )
          .slice(0, 4)
      : [];
  } catch {
    return [];
  }
}
function route() {
  return read85(new URLSearchParams(location.hash.split("?")[1]));
}
export default function Universe({
  code,
  pick,
}: {
  code: Code;
  pick: (c: Code) => void;
}) {
  const t = useT(),
    [s, set] = useState(() => active10()?.universe ?? route()),
    [playing, play] = useState(false),
    [layer, view] = useState(0),
    [flat, mode] = useState(
      () =>
        light10() ||
        matchMedia("(max-width:700px), (prefers-reduced-motion:reduce)")
          .matches,
    ),
    [failed, fail] = useState(false),
    [pins, store] = useState(saved),
    [privateMode, temporary] = useState(false);
  useEffect(() => record10("universe", s, code), [s, code]);
  const svg = useRef<SVGSVGElement>(null);
  const history = s.month < 0;
  const track = useMemo(
    () => plan85(code, s.seed, s.discount),
    [code, s.seed, s.discount],
  );
  const now = track[Math.max(0, s.month)];
  const field = useMemo(
    () => field85(code, s),
    [code, s.band, s.budget, s.weather, s.clutter, s.capacity, s.bearing],
  );
  const a = useMemo(
    () => simulate85(field, s, now[0].n),
    [field, s.month, s.outage, s.duration, s.fail, s.backup, now],
  );
  const intact = useMemo(
    () => (a.down < 0 ? a : simulate85(field, { ...s, fail: -1 }, a.n)),
    [a, field],
  );
  const snapshot = history ? (s.month === -2 ? 2010 : 2020) : 0;
  const city = t(...(cities85[code] as [string, string]));
  const title =
    city + " · " + (history ? String(snapshot) : "M" + s.month + " / 60");
  function edit(k: keyof Scenario, v: number) {
    play(false);
    set((prev) => ({
      ...prev,
      [k]: v,
      ...(k === "budget" && prev.fail >= budgets[v] ? { fail: 0 } : {}),
    }));
  }
  function keep(xs: string[]) {
    store(xs);
    try {
      localStorage.setItem(key, JSON.stringify(xs));
    } catch {
      temporary(true);
    }
  }
  useEffect(() => {
    const read = () => {
      play(false);
      set(route());
    };
    window.addEventListener("hashchange", read);
    return () => window.removeEventListener("hashchange", read);
  }, []);
  useEffect(() => {
    if (!playing) return;
    if (s.month >= 60) {
      play(false);
      return;
    }
    const id = setTimeout(
      () => set((p) => ({ ...p, month: Math.min(60, p.month + 1) })),
      700,
    );
    return () => clearTimeout(id);
  }, [playing, s.month]);
  const options = (
    label: string,
    k: keyof Scenario,
    labels: string[],
    start = 0,
  ) => (
    <label>
      {label}
      <select
        aria-label={label}
        value={s[k]}
        onChange={(e) => edit(k, +e.target.value)}
      >
        {labels.map((v, i) => (
          <option key={i} value={i + start}>
            {v}
          </option>
        ))}
      </select>
    </label>
  );
  const slider = (
    label: string,
    k: keyof Scenario,
    min: number,
    max: number,
    step = 1,
  ) => (
    <Slider
      label={label}
      min={min}
      max={max}
      step={step}
      v={s[k]}
      set={(x) => edit(k, x)}
    />
  );
  const legend = history
    ? t(
        "Population weights · blue to gold",
        "أوزان السكان · من الأزرق إلى الذهبي",
      )
    : layer
      ? t(
          "Signal · purple below −105 dBm → mint above −70",
          "الإشارة · بنفسجي أقل من −105 إلى أخضر فوق −70",
        )
      : t(
          "Mint served · violet satellite · amber partial · coral unmet",
          "أخضر خدمة كاملة · بنفسجي قمر · برتقالي جزئي · أحمر عجز",
        );
  function exportMap() {
    const file = svg.current!.cloneNode(true) as SVGSVGElement;
    file.removeAttribute("class");
    file.removeAttribute("aria-hidden");
    const meta = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "metadata",
    );
    meta.textContent = JSON.stringify({
      code,
      scenario: s,
      legend,
      version: "8.5",
      type: history ? "population weights" : "fictional radio simulation",
    });
    file.append(meta);
    download(
      "Universe-" + code + "-" + (snapshot || "M" + s.month) + ".svg",
      new Blob([new XMLSerializer().serializeToString(file)], {
        type: "image/svg+xml",
      }),
    );
  }
  const pinned = useMemo(
    () =>
      pins.map((href) => {
        const params = new URLSearchParams(href.split("?")[1]),
          c = params.get("market") as Code,
          b = read85(params);
        const sim = simulate85(
          field85(c, b),
          b,
          plan85(c, b.seed, b.discount)[Math.max(0, b.month)][0].n,
        );
        return { href, c, b, sim };
      }),
    [pins],
  );
  const total = a.cells.reduce(
    (n, p) => n + (snapshot === 2010 ? p.old : p.pop),
    0,
  );
  const status = history
    ? t("Historical grid", "شبكة تاريخية")
    : a.down >= 0
      ? t("Outage", "انقطاع")
      : s.fail >= 0 && s.month >= s.outage + s.duration
        ? t("Restored", "استعادة")
        : t("Online", "متصل");
  return (
    <div className="universe85">
      <div className="tools85">
        <Country
          code={code}
          onChange={(c) => {
            if (active10()?.arena.turns.length) return;
            pick(c);
            play(false);
          }}
        />
        {!!active10()?.arena.turns.length && (
          <small>
            {t(
              "Market locked while Arena has committed turns.",
              "السوق مقفل أثناء وجود جولات معتمدة في الساحة.",
            )}
          </small>
        )}
        <button aria-pressed={flat || failed} onClick={() => mode(true)}>
          2D
        </button>
        <button
          disabled={failed}
          aria-pressed={!flat && !failed}
          onClick={() => mode(false)}
        >
          3D
        </button>
        {!history && (
          <select
            aria-label={t("Map layer", "طبقة الخريطة")}
            value={layer}
            onChange={(e) => view(+e.target.value)}
          >
            <option value={0}>{t("Service", "الخدمة")}</option>
            <option value={1}>{t("Signal", "الإشارة")}</option>
          </select>
        )}
        <button onClick={exportMap}>
          <Download size={15} /> SVG
        </button>
        <button
          onClick={() => {
            play(false);
            set(initial85);
            view(0);
          }}
        >
          <RotateCcw size={15} /> {t("Reset", "إعادة")}
        </button>
        <button
          onClick={() => {
            const h = link85(code, s);
            keep([h, ...pins.filter((p) => p !== h)].slice(0, 4));
          }}
        >
          <Bookmark size={15} />
          {t("Save scenario", "حفظ السيناريو")}
        </button>
      </div>
      <div className="layout85">
        <div className="stage85">
          <div className="top85">
            <div>
              <small>
                {history
                  ? t("WORLDPOP / HISTORICAL", "تاريخي")
                  : t("SIMULATION / TIDE", "محاكاة")}
              </small>
              <h2>{title}</h2>
            </div>
            <b data-down={a.down >= 0}>{status}</b>
          </div>
          <div className="viewport85">
            {!(flat || failed) && (
              <Sky
                data={a}
                s={s}
                layer={layer}
                capacity={field.capacity}

                fail={() => fail(true)}
              />
            )}
            <svg
              ref={svg}
              role="img"
              aria-label={title + " · " + legend}
              className={flat || failed ? "map85" : "hide85"}
              viewBox="0 0 520 550"
              xmlns="http://www.w3.org/2000/svg"
              direction="ltr"
            >
              <rect width="520" height="550" fill="#07192e" />
              <text fill="#fff" x="20" y="21" fontSize="14">
                {title} · {history ? "WorldPop" : "SIMULATION"} · N ↑
              </text>
              {a.cells.map((p, i) => (
                <rect
                  key={i}
                  x={20 + p.x * 20}
                  y={32 + p.y * 20}
                  width={19}
                  height={19}
                  rx="2"
                  fill={shade85(p, s.month, layer)}
                >
                  <title>
                    {history
                      ? snapshot === 2010
                        ? p.old
                        : p.pop
                      : num(p.db) + " dBm · " + p.served + "/" + p.need}
                  </title>
                </rect>
              ))}
              {!history &&
                a.towers.map((st) => (
                  <g
                    key={st.id}
                    transform={
                      "translate(" +
                      (30 + st.x * 20) +
                      " " +
                      (42 + st.y * 20) +
                      ")"
                    }
                  >
                    {st.active && !!s.backup && (
                      <line
                        x2={450 - st.x * 20}
                        y2={-st.y * 20}
                        stroke="#ded6ff"
                        strokeDasharray="4 6"
                      />
                    )}
                    {st.active &&
                      [0, 120, 240].map((rot) => (
                        <path
                          key={rot}
                          transform={"rotate(" + (s.bearing + rot) + ")"}
                          d="M0 0L-10 -30L10 -30Z"
                          fill="#efffff"
                          opacity=".28"
                        />
                      ))}
                    <circle
                      r="11"
                      stroke="white"
                      fill={
                        !st.active
                          ? "#bc2143"
                          : st.used === field.capacity
                            ? "#a94b00"
                            : "#102245"
                      }
                    />
                    <text textAnchor="middle" y="4" fontSize="12" fill="white">
                      {st.j + 1}
                    </text>
                  </g>
                ))}
              {!history && !!s.backup && (
                <text x="466" y="43" fill="white">
                  SAT
                </text>
              )}
              <text x="20" y="535" fill="white" fontSize="12">
                {legend}
              </text>
            </svg>
          </div>
          <div className="legend85">
            {legend} · {t("Schematic map", "خريطة تخطيطية")}
          </div>
          {failed && (
            <p>
              {t(
                "3D unavailable. Showing the 2D map.",
                "العرض الثلاثي غير متاح. تظهر الخريطة الثنائية.",
              )}
            </p>
          )}
          <div className="line85">
            <button
              onClick={() => {
                if (s.month === 60) edit("month", -2);
                play(!playing);
              }}
            >
              {playing ? t("Pause", "إيقاف") : t("Play", "تشغيل")}
            </button>
            <input
              aria-label={t("Timeline", "الخط الزمني")}
              type="range"
              min={-2}
              max={60}
              value={s.month}
              onChange={(e) => edit("month", +e.target.value)}
            />
          </div>
          <div className="tools85">
            {[
              -2,
              -1,
              0,
              ...(s.fail < 0 ? [] : [s.outage, s.outage + s.duration]),
            ].map((m) => (
              <button
                key={m}
                aria-pressed={m === s.month}
                onClick={() => edit("month", m)}
              >
                {m === -2
                  ? "2010"
                  : m === -1
                    ? "2020"
                    : m === 0
                      ? t("Start M0", "بداية")
                      : m === s.outage
                        ? t("Outage M", "انقطاع ") + m
                        : t("Restore M", "استعادة ") + m}
              </button>
            ))}
          </div>
        </div>
        <section className="card setup85">
          <h3>{t("Network controls", "ضبط الشبكة")}</h3>
          {history ? (
            <>
              <h2>{num(total)}</h2>
              <p>
                {t(
                  "Population weight in this city window. The historical frames show two separate snapshots. Buildings are procedural. Select M0 to begin a hypothetical five-year run.",
                  "وزن السكان داخل النافذة. اللقطتان التاريخيتان منفصلتان والمباني افتراضية. اختر البداية لمحاكاة خمس سنوات.",
                )}
              </p>
              <button onClick={() => edit("month", 0)}>
                {t("Run simulation", "بدء المحاكاة")}
              </button>
            </>
          ) : (
            <>
              <div className="pair85">
                {options(
                  t("Active plan", "خطة المواقع"),
                  "budget",
                  budgets.map((n) => n + t(" sites", " مواقع")),
                )}
                {options(
                  t("Frequency", "التردد"),
                  "band",
                  bands.map((b) => b + " MHz"),
                )}
              </div>
              {options(t("Weather", "الطقس"), "weather", [
                t("Clear", "صاف"),
                t("Heat", "حرارة"),
                t("Heavy rain", "مطر غزير"),
                "NASA · 2024-04-16",
              ])}
              <small>
                {field.w.heat} °C · {field.w.rain} mm / {t("day", "يوم")}{" "}
                {s.weather === 3 && (
                  <a href={weather[code].url} target="_blank" rel="noreferrer">
                    NASA POWER ↗
                  </a>
                )}
              </small>
              {slider(t("Sector bearing °", "اتجاه القطاع"), "bearing", 0, 119)}
              {slider(
                t("Accounts per site", "حسابات لكل موقع"),
                "capacity",
                100,
                1000,
                25,
              )}
              {options(
                t("Site to disconnect", "موقع الانقطاع"),
                "fail",
                [t("None", "بدون"), ...a.towers.map((x) => "S" + (x.j + 1))],
                -1,
              )}
              <div className="tools85">
                {(["clutter", "backup"] as const).map((k, i) => (
                  <button
                    key={k}
                    aria-pressed={!!s[k]}
                    onClick={() => edit(k, 1 - s[k])}
                  >
                    {i
                      ? t("Satellite backup", "دعم فضائي")
                      : t("Buildings", "المباني")}
                  </button>
                ))}
              </div>
              <details>
                <summary>
                  {t("Timing and competition", "التوقيت والمنافسة")}
                </summary>
                {slider(t("Outage start", "بداية الانقطاع"), "outage", 1, 55)}
                {slider(t("Duration", "المدة"), "duration", 1, 6)}
                {slider(t("Tide price cut %", "خصم تايد"), "discount", 0, 40)}
                {slider(t("Seed", "البذرة"), "seed", 1, 99)}
              </details>
            </>
          )}
        </section>
      </div>
      {!history && (
        <>
          <Stats
            values={[
              [t("Tide served", "الخدمة"), a.served + " / " + a.n],
              [t("Signal reach", "وصول الإشارة"), pct(a.covered / a.n)],
              [t("Unserved", "دون خدمة"), a.lost],
              [t("Energy · kWh/day", "طاقة يومية"), num(a.energy)],
            ]}
          />
          <div className="layout85">
            <section className="card">
              <h3>
                {t("Site load", "حمل المواقع")} · {field.capacity}{" "}
                {t("per active site", "لكل موقع نشط")}
              </h3>
              {a.towers.map((st) => (
                <div key={st.id} className="load85">
                  <b>S{st.j + 1}</b>
                  <meter
                    max={field.capacity}
                    value={st.used}
                    aria-label={"S" + (st.j + 1)}
                  />
                  <span>{st.active ? st.used : "×"}</span>
                </div>
              ))}
              <p>
                {t("Reassigned", "أعيد توجيهها")} {a.handovers} ·{" "}
                {t("Satellite", "فضائي")} {a.satellite} / {120 * s.backup}
              </p>
              {a.down >= 0 && (
                <div className="delta85">
                  <b>
                    {t(
                      "Same month with all sites online",
                      "نفس الشهر مع تشغيل كل المواقع",
                    )}
                  </b>
                  <p>
                    {intact.served} / {a.n} {t("served", "مخدوم")} ·{" "}
                    {num(intact.energy)} kWh
                  </p>
                  <small>
                    {t("Change if restored", "التغير عند الاستعادة")}{" "}
                    <bdi>
                      {intact.served > a.served ? "+" : ""}
                      {intact.served - a.served}
                    </bdi>{" "}
                    {t("accounts", "حسابات")}
                  </small>
                </div>
              )}
            </section>
            <section className="card">
              <h3>{t("Account migration", "انتقال الحسابات")} · 3,000</h3>
              <svg
                className="migration85"
                data-moving={playing}
                aria-hidden="true"
                viewBox="0 0 300 95"
                direction="ltr"
              >
                {now.flatMap((op, i) =>
                  op.moves.map((count, j) => {
                    if (!count) return null;
                    const x = 38 + i * 112,
                      y = 38 + j * 112,
                      d = i < j ? -1 : 1;
                    const path =
                      "M" +
                      x +
                      " " +
                      (47 + 13 * d) +
                      " Q" +
                      (x + y) / 2 +
                      " " +
                      (47 + d * (Math.abs(i - j) * 18 + 18)) +
                      " " +
                      y +
                      " " +
                      (47 + 13 * d);
                    return (
                      <g key={i + "-" + j}>
                        <path
                          d={path}
                          stroke={colors[i]}
                          strokeWidth={Math.min(7, 1 + Math.sqrt(count) / 2)}
                          fill="none"
                          opacity=".42"
                        />
                        <path
                          className="trail85"
                          d={path}
                          fill="none"
                          stroke={colors[i]}
                          strokeWidth="2.5"
                          strokeDasharray="3 11"
                          strokeLinecap="round"
                        />
                      </g>
                    );
                  }),
                )}
                {brand.map((name, i) => (
                  <g key={i}>
                    <circle cx={38 + i * 112} cy="47" r="14" fill={colors[i]} />
                    <text
                      x={38 + i * 112}
                      y="52"
                      fill="#0a2242"
                      textAnchor="middle"
                      fontSize="14"
                      fontWeight="900"
                    >
                      {name[0]}
                    </text>
                  </g>
                ))}
              </svg>
              {now.map((op, i) => (
                <div className="op85" key={i}>
                  <b>
                    {brand[i]} · {op.n}
                  </b>
                  <div>
                    <i
                      style={{ width: pct(op.share), background: colors[i] }}
                    />
                  </div>
                  <small>
                    {op.moves.map((v, j) =>
                      j === i ? null : (
                        <span key={j}>
                          {v} → {brand[j]}　
                        </span>
                      ),
                    )}
                  </small>
                </div>
              ))}
            </section>
          </div>
        </>
      )}
      <section className="card">
        <h3>
          {t("Saved comparisons", "المقارنات المحفوظة")} · {pins.length}/4
        </h3>
        {privateMode && (
          <p>
            {t("Storage unavailable. Kept in memory only.", "الحفظ مؤقت فقط.")}
          </p>
        )}
        {!pins.length && (
          <p>
            {t(
              "Save a scenario, change a setting and save again to compare. Each link restores the settings.",
              "احفظ سيناريو ثم غيّر الإعدادات واحفظ مرة أخرى للمقارنة.",
            )}
          </p>
        )}
        {pinned.map(({ href, c, b, sim }) => (
          <div key={href} className="pin85">
            <a
              href={href}
              onClick={() => {
                play(false);
                set(b);
                pick(c);
              }}
            >
              {c} ·{" "}
              {b.month < 0
                ? b.month === -2
                  ? 2010
                  : 2020
                : "M" +
                  b.month +
                  " · " +
                  budgets[b.budget] +
                  " × " +
                  bands[b.band] +
                  " MHz"}
            </a>
            {b.month >= 0 && (
              <span>
                {pct(sim.served / sim.n)} {t("served", "مخدوم")} ·{" "}
                {num(sim.energy)} kWh
              </span>
            )}
            <button onClick={() => keep(pins.filter((x) => x !== href))}>
              {t("Remove", "حذف")}
            </button>
          </div>
        ))}
      </section>
      <details className="card">
        <summary>
          {t(
            "Methods, assumptions and linked labs",
            "المنهجية والافتراضات والمختبرات",
          )}
        </summary>
        <p>
          {t(
            "Each cell spans about 3 km. Terrain and normalized WorldPop weights are sampled from public grids. Buildings, sectors, satellite links and users are schematic. The optimizer maximizes population reach within a fixed radius. This new simulation tests those sites under different assumptions.",
            "تمثل الخلية نحو ٣ كم مع تضاريس وأوزان سكانية عامة. المباني والقطاعات والأقمار والمستخدمون افتراضيون. تختبر المحاكاة مواقع التغطية وفق افتراضات مختلفة.",
          )}
        </p>
        <p>
          {t(
            "Tide demand follows the operator economy. Radio performance does not change prices or switching. Only signals at or above −105 dBm qualify. Remaining demand tries weaker sites, then up to 120 backup slots. Energy is a daily scenario estimate. The weather replay applies historical daily data to every simulated month. No measured carrier coverage is shown.",
            "يتبع الطلب اقتصاد المشغلين دون تأثير عكسي. الحد الأدنى للإشارة −105. يوزع الفائض ثم يستخدم ١٢٠ حساباً احتياطياً. الطاقة تقديرية ويتكرر طقس اليوم نفسه. لا توجد تغطية فعلية للمشغلين.",
          )}
        </p>
        <div className="tools85">
          {["command", "terrain", "placement", "economy"].map((id, i) => (
            <a
              key={id}
              href={
                "#" +
                id +
                "?market=" +
                code +
                "&seed=" +
                s.seed +
                "&discount=" +
                s.discount +
                "&month=" +
                Math.max(0, s.month) +
                "&budget=" +
                s.budget
              }
            >
              {
                [
                  t("Globe", "العالم"),
                  t("Terrain", "التضاريس"),
                  t("Siting", "المواقع"),
                  t("Economy", "الاقتصاد"),
                ][i]
              }{" "}
              ↗
            </a>
          ))}
        </div>
      </details>
    </div>
  );
}
