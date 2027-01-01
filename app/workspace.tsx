"use client";
import { MonitorOutcomes } from "./monitoring";
import audit from "../lib/reliability.json";
import { Executive, useReport, LocalWriter, extraQuery } from "./writer";
import { Correlations } from "./inspector";
import { Board } from "./board";
import { useState, useEffect, useRef } from "react";
import Papa from "papaparse";
import { useT, Country, download, panel, compact, num, pct } from "./common";
import { Code, codes, markets } from "../lib/catalog";
import { example, score, Row } from "../lib/score";
import { outlook } from "../lib/simulation";
import model from "../lib/model.json";
import { applyReport } from "../lib/feed";
import frontier from "../lib/frontier.json";

export function Trust() {
  const t = useT(),
    [state, report] = useState(""),
    [sources, show] = useState<string[][]>([]);
  async function check() {
    report(t("Checking…", "جار التحقق"));
    try {
      const r = await fetch(
        "https://raw.githubusercontent.com/MODRIC1009/Telecom-Churn-Prediction/main/data/tariffs.json",
        {
          cache: "no-store",
          credentials: "omit",
          referrerPolicy: "no-referrer",
        },
      );
      if (!r.ok) throw Error();
      const data = await r.json();
      applyReport(data);
      show(data.sources);
      report(
        data.checked + " · " + data.quotes.length + " " + t("quotes", "عرض"),
      );
    } catch {
      show([]);
      report(
        t(
          "Report expired, invalid or offline. The dated catalogue remains available.",
          "التقرير غير متاح أو قديم. الكتالوج المؤرخ متاح.",
        ),
      );
    }
  }
  return (
    <>
      <section>
        <h3>{t("Evidence and lineage", "الأدلة ومصادرها")}</h3>
        {[
          [
            t("Observed", "مرصود"),
            "World Bank / ITU → data/market → backend.market → lib/market.json",
            "overview",
          ],
          [
            t("Validated", "اختبار"),
            "Telco sample → backend.frontier → 5 × 3 CV → model arena",
            "frontier",
          ],
          [
            t("Predicted", "متوقع"),
            "Sample → backend.train → model.json → local inference",
            "predict",
          ],
          [
            t("Simulated", "محاكاة"),
            "Inputs → 2,000 scenarios → P05 / P50 / P95",
            "twin",
          ],
        ].map(([k, v, link]) => (
          <div className="stack3" key={k}>
            <a href={"#" + link}>{k}</a>
            <small dir="ltr">{v}</small>
          </div>
        ))}
        <p>
          {t(
            "No subscriber-level carrier validation. The production score uses logistic regression fitted on the separate sample split.",
            "لا يوجد تحقق على مستوى مشتركي المشغلين. يعتمد التنبؤ على انحدار لوجستي لعينة منفصلة.",
          )}
        </p>
        <a href="https://github.com/MODRIC1009/Telecom-Churn-Prediction/tree/main/backend">
          {t("Explore training code", "شفرة التدريب")} ↗
        </a>
      </section>
      <div className="grid two">
        <section>
          <h3>{t("Model registry", "سجل النماذج")}</h3>
          <p>Logistic · {model.counts.join(" / ")}</p>
          <small style={{ overflowWrap: "anywhere" }}>
            SHA-256 · {model.digest}
          </small>
          {Object.entries(frontier.versions).map(([k, v]) => (
            <div className="stack3" key={k}>
              {k}
              <b>{v}</b>
            </div>
          ))}
        </section>
        <section>
          <h3>{t("Completeness · 2000–2025", "اكتمال البيانات")}</h3>
          {codes.map((c) => {
            const a = Object.values(panel[c]).flat();
            const n = a.filter((x) => x != null).length;
            return (
              <div className="stack3" key={c}>
                {c}
                <div className="track3" style={{ flex: 1 }}>
                  <div style={{ width: pct(n / a.length) }} />
                </div>
                <b>
                  {n}/{a.length}
                </b>
              </div>
            );
          })}
          <p>
            {t(
              "Non-missing observations across five indicators. Gaps are excluded from analysis.",
              "القيم المتاحة في خمسة مؤشرات.",
            )}
          </p>
        </section>
      </div>
      <section>
        <h3>{t("Tariff source health", "حالة مصادر الأسعار")}</h3>
        <p>
          {t(
            "Retrieve the daily public report from GitHub. Reports expire after 72 hours.",
            "تحميل تقرير الأسعار من غيت هب. تنتهي صلاحيته بعد ٧٢ ساعة.",
          )}
        </p>
        <button onClick={check}>{t("Check sources", "تحقق من المصادر")}</button>
        <p role="status">{state}</p>
        {sources.map(([url, s]) => (
          <div className="stack3" key={url}>
            <a href={url}>{new URL(url).hostname} ↗</a>
            <b>{s}</b>
          </div>
        ))}
      </section>
    </>
  );
}

const years = Array.from({ length: 26 }, (_, i) => 2000 + i);
export function Brief({ code, pick }: { code: Code; pick: (c: Code) => void }) {
  const t = useT(),
    [year, date] = useState(2025),
    [metric, set] = useState(0),
    [q, ask] = useState(""),
    [reply, display] = useState(""),
    [history, keep] = useState<string[]>([]),
    [scope, selectScope] = useState<Code[]>([]),
    [pinned, pin] = useState<Code[]>([]),
    [h, horizon] = useState(1),
    graph = useRef<SVGSVGElement>(null);
  const labels = [
    t("Mobile subscriptions", "اشتراكات الجوال"),
    t("Fixed broadband", "النطاق الثابت"),
    t("Mobile per 100", "الجوال لكل مئة"),
    t("Internet %", "الإنترنت ٪"),
    t("Population", "السكان"),
  ];
  const name = (c: Code) => t(markets[c][0], markets[c][1]);
  useEffect(() => {
    try {
      pin(
        codes.filter((c) =>
          localStorage.getItem("gsWatch")?.split(",").includes(c),
        ),
      );
    } catch {}
  }, []);
  const watch = pinned.length ? pinned : codes;
  const rows = watch
    .map((c) => ({
      market: name(c),
      indicator: labels[metric],
      year,
      value: panel[c][year][metric],
      source: "World Bank / ITU",
    }))
    .sort((a, b) => Number(b.value) - Number(a.value));
  const max = Math.max(...rows.map((r) => r.value ?? 0), 1);
  const sections = useReport(code, year, metric, labels[metric]);
  function answer(v: string) {
    if (reply) keep([...history.slice(-4), reply]);
    display(v);
  }
  function respond() {
    const text = q.toLowerCase(),
      when = text.match(/\b(?:200\d|201\d|202[0-5])\b/g)?.map(Number) ?? [year];
    const all = codes.filter(
      (c) =>
        text.includes(markets[c][0].toLowerCase()) ||
        text.includes(markets[c][1]) ||
        new RegExp(
          "\\b" + (c === "ARE" ? "(?:uae|emirates)" : c.toLowerCase()) + "\\b",
        ).test(text),
    );
    const current = all.length ? all[0] : code;
    const special = extraQuery(q, current, t("en", "ar") === "ar");
    if (special) {
      pick(current);
      answer(special);
      return;
    }
    const k = /internet|انترنت|إنترنت/.test(text)
      ? 3
      : /broadband|ثابت/.test(text)
        ? 1
        : /population|سكان/.test(text)
          ? 4
          : /per 100|لكل/.test(text)
            ? 2
            : /mobile|جوال|هاتف/.test(text)
              ? 0
              : reply &&
                  (/20[0-9]{2}|growth|and |what about|نمو|ماذا/.test(text) ||
                    all.length > 0)
                ? metric
                : -1;
    if (k < 0 || /20(?:2[6-9]|[3-9]\d)/.test(text)) {
      answer(
        t(
          "Ask about mobile, broadband, internet or population from 2000–2025.",
          "اسأل عن الجوال أو الإنترنت أو السكان بين 2000 و2025.",
        ),
      );
      return;
    }
    const y = when.at(-1)!,
      first = when.length > 1 ? when[0] : y - 1,
      change = when.length > 1 || /growth|change|نمو|تغير/.test(text);
    const selected = all.length
      ? all
      : /all|gcc|الخليج/.test(text) || !scope.length
        ? codes
        : scope;
    selectScope(selected);
    const list = selected
      .map((c) => {
        const a = panel[c][y][k],
          b = panel[c][first]?.[k];
        return {
          c,
          v: change ? (a == null || !b ? null : 100 * (a / b - 1)) : a,
        };
      })
      .filter((a) => a.v != null)
      .sort((a, b) => Number(b.v) - Number(a.v));
    answer(
      labels[k] +
        " · " +
        (change ? first + " → " : "") +
        y +
        " · " +
        (list
          .map((r) => name(r.c) + " " + num(r.v!) + (change ? "%" : ""))
          .join(" · ") || "—"),
    );
    set(k);
    date(y);
    if (list.length) pick(list[0].c);
  }
  const chart = () => new XMLSerializer().serializeToString(graph.current!);
  async function exportFile(type: string) {
    if (type === "CSV") return download("brief.csv", Papa.unparse(rows));
    if (type === "SVG")
      return download(
        "chart.svg",
        new Blob([chart()], { type: "image/svg+xml" }),
      );
    if (type === "PDF") return window.print();
    if (type === "Excel") {
      const Excel = (await import("exceljs")).default,
        book = new Excel.Workbook(),
        sheet = book.addWorksheet("GulfSignal");
      sheet.addRow(Object.keys(rows[0]));
      rows.forEach((r) => sheet.addRow(Object.values(r)));
      sheet.columns.forEach((c) => (c.width = 29));
      download(
        "brief.xlsx",
        new Blob([(await book.xlsx.writeBuffer()) as ArrayBuffer]),
      );
      return;
    }
    const img = new Image();
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(chart());
    await img.decode();
    const canvas = document.createElement("canvas");
    canvas.width = 1600;
    canvas.height = 800;
    canvas.getContext("2d")!.drawImage(img, 0, 0, 1600, 800);
    if (type === "PNG") {
      canvas.toBlob((b) => b && download("chart.png", b));
      return;
    }
    const Deck = (await import("pptxgenjs")).default,
      deck = new Deck();
    deck.layout = "LAYOUT_WIDE";
    const slide = deck.addSlide();
    slide.addImage({
      data: canvas.toDataURL(),
      x: 0.33,
      y: 0.5,
      w: 12.67,
      h: 6.34,
    });
    for (const [title, body] of sections) {
      const page = deck.addSlide();
      page.background = { color: "081E3E" };
      page.addText(
        "GULFSIGNAL   /   " + new Date().toISOString().slice(0, 10),
        {
          x: 0.8,
          y: 0.5,
          w: 11.6,
          h: 0.35,
          fontSize: 13,
          bold: true,
          color: "60DECC",
        },
      );
      page.addText(title, {
        x: 0.8,
        y: 1.15,
        w: 11.6,
        h: 0.8,
        fontSize: 31,
        bold: true,
        color: "FFFFFF",
        rtlMode: document.documentElement.dir === "rtl",
      });
      page.addText(body, {
        x: 0.8,
        y: 2.2,
        w: 11.6,
        h: 4.8,
        valign: "top",
        breakLine: true,
        fontSize: 20,
        color: "CBE5FF",
        fit: "shrink",
        rtlMode: document.documentElement.dir === "rtl",
      });
    }
    await deck.writeFile({ fileName: "GulfSignal.pptx" });
  }
  const values: number[] = [];
  for (let y = year; y >= 2000; y--) {
    const a = panel[code][y][0];
    if (a == null) break;
    values.unshift(a);
  }
  return (
    <>
      <section>
        <h3>{t("Ask the market panel", "اسأل عن السوق")}</h3>
        <p>
          {t(
            "Local keyword search · Try “Mobile growth UAE Oman 2015 2025”. Two years give relative change.",
            "بحث محلي · جرّب نمو الجوال عمان 2015 2025. سنتان لحساب التغير النسبي.",
          )}
        </p>
        <form
          className="row"
          onSubmit={(e) => {
            e.preventDefault();
            respond();
          }}
        >
          <input
            style={{ flex: 1 }}
            aria-label="Ask"
            value={q}
            onChange={(e) => ask(e.target.value)}
          />
          <button className="primary">{t("Calculate", "احسب")}</button>
        </form>
        {history.map((a, i) => (
          <p key={i}>
            <small>{a}</small>
          </p>
        ))}
        <p role="status">{reply}</p>
        <small>
          {t(
            "Follow up with a year or country. Or ask about a forecast, default churn score or campaign budget in AED.",
            "تابع بعام أو سوق أو اسأل عن توقع أو خطر المغادرة أو ميزانية حملة.",
          )}
        </small>
        {reply && (
          <>
            <LocalWriter key={reply} facts={reply} />
            <a href="#sources">{t("Evidence", "الأدلة")}</a> ·{" "}
            <a href="#twin">{t("Simulate", "محاكاة")}</a>
          </>
        )}
      </section>
      <section>
        <div className="toolbar">
          <select
            aria-label="Brief metric"
            value={metric}
            onChange={(e) => set(+e.target.value)}
          >
            {labels.map((l, i) => (
              <option key={i} value={i}>
                {l}
              </option>
            ))}
          </select>
          <select
            aria-label="Brief year"
            value={year}
            onChange={(e) => date(+e.target.value)}
          >
            {years.map((y) => (
              <option key={y}>{y}</option>
            ))}
          </select>
        </div>
        <small>
          {t(
            "Watchlist · select markets to filter this chart",
            "قائمة متابعة · اختر الأسواق للرسم",
          )}
        </small>
        <div className="toolbar">
          {codes.map((c) => (
            <button
              key={c}
              aria-pressed={pinned.includes(c)}
              onClick={() => {
                const a = pinned.includes(c)
                  ? pinned.filter((k) => k !== c)
                  : [...pinned, c];
                pin(a);
                try {
                  localStorage.setItem("gsWatch", a.join(","));
                } catch {}
              }}
            >
              {c}
            </button>
          ))}
        </div>
        <svg
          ref={graph}
          xmlns="http://www.w3.org/2000/svg"
          width="800"
          height="400"
          viewBox="0 0 800 400"
          className="visual"
          style={{ height: "auto" }}
          direction="ltr"
          role="img"
          aria-label={labels[metric]}
        >
          <rect width="800" height="400" rx="18" fill="#081e3e" />
          <g fontFamily="Arial,sans-serif" fill="white">
            <text x="32" y="45" fontSize="22">
              {labels[metric]} · {year}
            </text>
            {rows.map((r, i) => (
              <g
                key={r.market}
                transform={"translate(32 " + (85 + i * 47) + ")"}
              >
                <text y="15">{r.market}</text>
                <rect
                  x="185"
                  width={(440 * (r.value ?? 0)) / max}
                  height="20"
                  rx="5"
                  fill={i === 0 ? "#5af3d3" : "#499cff"}
                />
                <text x="735" textAnchor="end" y="15">
                  {r.value == null ? "—" : num(r.value)}
                </text>
              </g>
            ))}
            <text x="32" y="377" fill="#a6c6ec">
              GulfSignal / World Bank · ITU / CC BY 4.0
            </text>
          </g>
        </svg>
        <div className="toolbar">
          {["CSV", "Excel", "SVG", "PNG", "PowerPoint", "PDF"].map((k) => (
            <button key={k} onClick={() => exportFile(k)}>
              {k}
            </button>
          ))}
        </div>
      </section>
      <section>
        <h3>{t("Mobile outlook · experimental", "توقع الجوال · تجريبي")}</h3>
        <div className="toolbar">
          <Country code={code} onChange={pick} />
          <select
            aria-label="Horizon"
            value={h}
            onChange={(e) => horizon(+e.target.value)}
          >
            {[1, 2, 3, 4, 5].map((i) => (
              <option key={i} value={i}>
                {year + i}
              </option>
            ))}
          </select>
        </div>
        <p>
          {t(
            "Forecast from selected year. Historical error is rolling one-year MAE in subscriptions.",
            "التوقع من العام المحدد. الخطأ التاريخي متوسط مطلق لسنة واحدة.",
          )}
        </p>
        {outlook(values, h).map((r, i) => (
          <div className="stack3" key={i}>
            {["Persistence", "Linear trend", "Damped Holt"][i]}
            <small>
              MAE {compact(r.mae)} · n={r.n}
            </small>
            <b>{compact(r.prediction)}</b>
          </div>
        ))}
        {values.length < 8 && (
          <p>
            {t("Need eight consecutive years.", "يلزم ثماني سنوات متتالية.")}
          </p>
        )}
      </section>
      <Executive sections={sections} />
      <Board code={code} metric={metric} labels={labels} year={year} />
    </>
  );
}

export function Profile() {
  const t = useT(),
    [rows, load] = useState<string[][]>([]),
    [message, fail] = useState(""),
    [mapping, map] = useState<Record<string, string>>({}),
    [output, result] = useState<
      { row: number; risk: number; cluster: number; review: boolean }[]
    >([]),
    [invalid, reject] = useState(0);
  const headers = rows[0] || [],
    body = rows.slice(1),
    keys = Object.keys(example);
  async function read(file: File) {
    load([]);
    result([]);
    fail("");
    reject(0);
    try {
      if (file.size > 5000000) throw Error();
      let data: string[][] = [];
      if (file.name.toLowerCase().endsWith(".xlsx")) {
        const Excel = (await import("exceljs")).default,
          book = new Excel.Workbook();
        await book.xlsx.load(await file.arrayBuffer());
        const s = book.worksheets[0];
        if (s.rowCount > 10001 || s.columnCount > 80) throw Error();
        s.eachRow((row) => {
          data.push(
            Array.from(
              { length: s.columnCount },
              (_, i) => row.getCell(i + 1).text,
            ),
          );
        });
      } else {
        const r = Papa.parse<string[]>(await file.text(), {
          skipEmptyLines: "greedy",
        });
        if (r.errors.length) throw Error();
        data = r.data;
      }
      const [h, ...a] = data;
      if (
        !a.length ||
        a.length > 10000 ||
        h.length > 80 ||
        new Set(h).size !== h.length ||
        h.some((v) => !v.trim()) ||
        a.some((r) => r.length !== h.length)
      )
        throw Error();
      load(data);
      map(
        Object.fromEntries(
          keys.map((k) => [
            k,
            h.find((v) => v.toLowerCase() === k.toLowerCase()) || "",
          ]),
        ),
      );
    } catch {
      fail(
        t(
          "Check the file, unique headers and size limits.",
          "تحقق من الملف والعناوين والحجم.",
        ),
      );
    }
  }
  function run() {
    const out = [];
    for (const [i, a] of body.entries()) {
      const row: Row = Object.fromEntries(
        keys.map((k) => [k, a[headers.indexOf(mapping[k])].trim()]),
      );
      try {
        const s = score(row);
        out.push({
          row: i + 1,
          risk: s.risk,
          cluster: s.segment,
          review: s.distance > audit.limit,
        });
      } catch {}
    }
    result(out);
    reject(body.length - out.length);
  }
  return (
    <>
      <section>
        <h3>{t("Profile a local table", "تحليل جدول محلي")}</h3>
        <p>
          {t(
            "Use de-identified CSV or XLSX files only. First worksheet, 5 MB, 80 fields, 10,000 records. Data stays in this tab. Identity warnings use header names only.",
            "ملفات دون معرفات فقط. الورقة الأولى، ٥ ميجابايت، ٨٠ عموداً و١٠ آلاف سجل. المعالجة محلية.",
          )}
        </p>
        <input
          type="file"
          accept=".csv,.xlsx"
          onChange={(e) => e.target.files?.[0] && read(e.target.files[0])}
        />
        <p role="alert">{message}</p>
      </section>
      {body.length > 0 && (
        <>
          <Correlations rows={rows} />
          <section>
            <h3>
              {body.length} {t("records", "سجل")} ·{" "}
              {body.length - new Set(body.map((r) => JSON.stringify(r))).size}{" "}
              {t("duplicates", "مكرر")}
            </h3>
            <div className="scroll3">
              <table>
                <thead>
                  <tr>
                    {[
                      t("Field", "الحقل"),
                      t("Missing", "مفقود"),
                      t("Unique", "فريد"),
                      t("Median", "الوسيط"),
                      t("IQR outliers", "قيم متطرفة"),
                    ].map((k) => (
                      <th key={k}>{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {headers.map((k, i) => {
                    const a = body.map((r) => r[i].trim()).filter(Boolean),
                      v = a.map(Number).sort((a, b) => a - b),
                      ok = v.length > 0 && v.every(Number.isFinite),
                      q = (p: number) => v[Math.floor(v.length * p)],
                      d = 1.5 * (q(0.75) - q(0.25));
                    return (
                      <tr key={k}>
                        <td>
                          {/name|address|phone|id$|email|mobile|passport|iban/i.test(
                            k,
                          )
                            ? "⚠ "
                            : ""}
                          {k}
                        </td>
                        <td>{body.length - a.length}</td>
                        <td>{new Set(a).size}</td>
                        <td>{ok ? num(q(0.5)) : "—"}</td>
                        <td>
                          {ok
                            ? v.filter(
                                (x) => x < q(0.25) - d || x > q(0.75) + d,
                              ).length
                            : "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
          <section>
            <h3>{t("Map to sample model", "ربط الأعمدة بالنموذج")}</h3>
            <div className="grid">
              {keys.map((k) => (
                <label key={k}>
                  {k}
                  <select
                    value={mapping[k]}
                    onChange={(e) => {
                      map({ ...mapping, [k]: e.target.value });
                      result([]);
                      reject(0);
                    }}
                  >
                    <option value="">—</option>
                    {headers.map((v) => (
                      <option key={v}>{v}</option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
            <button
              className="primary"
              disabled={
                Object.values(mapping).includes("") ||
                new Set(Object.values(mapping)).size !== keys.length
              }
              onClick={run}
            >
              {t("Score compatible rows", "تحليل السجلات المتوافقة")}
            </button>
            {(output.length > 0 || invalid > 0) && (
              <p>
                {output.length} {t("scored", "سجل")} · {invalid}{" "}
                {t("invalid", "غير متوافق")}
              </p>
            )}
            {output.length > 0 && (
              <button
                onClick={() => download("local-risk.csv", Papa.unparse(output))}
              >
                {t("Download scores", "تنزيل النتائج")}
              </button>
            )}
          </section>
          {output.length > 0 && (
            <MonitorOutcomes
              key={JSON.stringify(mapping)}
              rows={output}
              records={body}
              headers={headers}
            />
          )}
        </>
      )}
    </>
  );
}
