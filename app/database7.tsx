import { useState, useRef, useEffect } from "react";
import { compareLocal } from "../lib/local7";
import * as duck from "@duckdb/duckdb-wasm";
import { tableToIPC } from "apache-arrow";
import data from "../lib/world7.json";
import { download, useT, num } from "./common";
import { Stats } from "./five";

const sql0 =
  "SELECT market, mobile FROM sample WHERE yr = 2024 ORDER BY mobile DESC LIMIT 12";
const quote = (s: string) => '"' + s.replaceAll('"', '""') + '"';
const format = (v: any) =>
  v == null ? "—" : typeof v === "number" ? num(v) : String(v);
function check(sql: string, fields: string[]) {
  if (
    sql.length > 1000 ||
    !/^select\s/i.test(sql.trim()) ||
    !/\sfrom\s+sample(\s|$)/i.test(sql) ||
    /[;\\'\x60]|--|\/\*|\*\//.test(sql)
  )
    return false;
  const names = Array.from(sql.matchAll(/"((?:[^"]|"")*)"/g), (a) =>
    a[1].replaceAll('""', '"'),
  );
  if (names.some((n) => !fields.includes(n))) return false;
  const stripped = sql.replace(/"(?:[^"]|"")*"/g, "col");
  if (!/^[a-z0-9_\s.*(),=<>+\-/%]+$/i.test(stripped)) return false;
  const allowed = new Set(
    "select from sample col as where and or is not null group by order asc desc limit count avg min max sum round stddev median distinct having abs sqrt lower upper".split(
      " ",
    ),
  );
  return (
    (stripped.match(/[a-z_][a-z0-9_]*/gi) || []).every(
      (k) => allowed.has(k.toLowerCase()) || fields.includes(k),
    ) &&
    [...stripped.matchAll(/([a-z_][a-z0-9_]*)\s*\(/gi)].every((a) =>
      [
        "count",
        "avg",
        "min",
        "max",
        "sum",
        "round",
        "stddev",
        "median",
        "abs",
        "sqrt",
        "lower",
        "upper",
        "select",
      ].includes(a[1].toLowerCase()),
    )
  );
}
const initial = Object.entries(data.data).flatMap(([country, year]) =>
  Object.entries(year).map(([y, v]) => [country, y, ...v].join(",")),
);
const csv =
  "market,yr,mobile,broadband,internet,lines,population\n" + initial.join("\n");
type State = { db: duck.AsyncDuckDB; c: duck.AsyncDuckDBConnection };
export default function Database() {
  const t = useT(),
    engine = useRef<State | null>(null),
    generation = useRef(0);
  const [msg, info] = useState(""),
    [busy, set] = useState(false),
    [cols, fields] = useState<string[]>([]),
    [q, write] = useState(sql0),
    [dataRows, rows] = useState<string[][]>([]),
    [header, names] = useState<string[]>([]),
    [profile, stats] = useState<string[][]>([]),
    [audit, track] = useState<string[]>([]),
    [question, ask] = useState(""),
    [measure, metric] = useState("mobile"),
    [dimension, group] = useState("market"),
    [method, choose] = useState("AVG"),
    [history, log] = useState<string[]>([]),
    [changed, diff] = useState(""),
    [omit, drop] = useState(true);
  const [label, target] = useState(""),
    [analysis, report] = useState<ReturnType<typeof compareLocal> | null>(null);
  const numeric = profile
    .filter((a) => /INT|DOUBLE|FLOAT|DECIMAL/.test(a[1]))
    .map((a) => a[0]);
  async function study() {
    const s = engine.current;
    if (!s) return;
    set(true);
    report(null);
    try {
      const inputs = numeric
        .filter(
          (k) =>
            k !== label &&
            !/(id$|churn|outcome|target|label|score|risk)/i.test(k),
        )
        .slice(0, 12);
      const result = await s.c.query(
        "SELECT " +
          [...inputs, label].map(quote).join(",") +
          " FROM sample LIMIT 5000",
      );
      report(
        compareLocal(
          result.toArray().map((r) => r.toJSON()),
          inputs,
          label,
        ),
      );
      info(t("Local model comparison complete", "اكتملت المقارنة"));
    } catch (e) {
      info(String(e).slice(0, 250));
    } finally {
      set(false);
    }
  }
  const ipc = useRef<Uint8Array | null>(null);
  function clear() {
    generation.current++;
    engine.current?.db.terminate();
    engine.current = null;
    report(null);
    target("");
    fields([]);
    rows([]);
    stats([]);
    names([]);
    track([]);
    diff("");
    log([]);
    ipc.current = null;
    write(sql0);
    info("");
    ask("");
    set(false);
  }
  useEffect(
    () => () => {
      generation.current++;
      engine.current?.db.terminate();
    },
    [],
  );
  async function run(sql: string, session = engine.current, keys = cols) {
    if (!session || !check(sql, keys)) {
      info(
        t(
          "Use one SELECT from sample with the listed fields and supported aggregates.",
          "استخدم استعلام SELECT واحداً من sample.",
        ),
      );
      return;
    }
    set(true);
    info("");
    const start = performance.now();
    try {
      const result = await session.c.query(
        "SELECT * FROM (" + sql + ") AS result LIMIT 500",
      );
      if (engine.current !== session) return;
      const f = result.schema.fields.map((x) => x.name);
      ipc.current = tableToIPC(result, "stream");
      names(f);
      rows(result.toArray().map((v) => f.map((k) => format(v[k]))));
      write(sql);
      log((a) => [sql, ...a.filter((v) => v !== sql)].slice(0, 10));
      info(
        result.numRows +
          " rows · " +
          num(performance.now() - start) +
          " ms · Arrow IPC " +
          num(ipc.current.length) +
          " B",
      );
    } catch (e) {
      info(String(e).slice(0, 240));
    } finally {
      set(false);
    }
  }
  async function load(file?: File) {
    const prior = profile.map((a) => a.slice(0, 2).join("/"));
    clear();
    set(true);
    info(t("Starting a local database…", "تشغيل قاعدة البيانات المحلية…"));
    const gen = generation.current;
    let db: duck.AsyncDuckDB | undefined;
    try {
      if (file && file.size > 12e6) throw Error("12 MB maximum");
      const bundle = await duck.selectBundle({
        mvp: {
          mainModule: "/engine/duckdb-mvp.wasm",
          mainWorker: "/engine/duckdb-browser-mvp.worker.js",
        },
        eh: {
          mainModule: "/engine/duckdb-eh.wasm",
          mainWorker: "/engine/duckdb-browser-eh.worker.js",
        },
      });
      db = new duck.AsyncDuckDB(
        new duck.VoidLogger(),
        new Worker(bundle.mainWorker!),
      );
      await db.instantiate(bundle.mainModule);
      await db.open({ maximumThreads: 1 });
      const c = await db.connect();
      if (gen !== generation.current) {
        db.terminate();
        return;
      }
      const session = (engine.current = { db, c });
      const ext = file?.name.split(".").pop()?.toLowerCase() || "csv";
      const buf = file
        ? new Uint8Array(await file.arrayBuffer())
        : new TextEncoder().encode(csv);
      const bytes = buf.byteLength;
      if (["arrow", "ipc"].includes(ext))
        await c.insertArrowFromIPCStream(buf, { name: "sample", create: true });
      else {
        const name = ext === "parquet" ? "table.parquet" : "table.csv";
        await db.registerFileBuffer(name, buf);
        await c.query(
          "CREATE TABLE sample AS SELECT * FROM " +
            (ext === "parquet"
              ? "read_parquet('table.parquet')"
              : "read_csv_auto('table.csv',header=true)") +
            " LIMIT 100001",
        );
      }
      const summary = (await c.query("DESCRIBE sample")).toArray();
      const keys = summary.map((v) => String(v.column_name));
      if (!keys.length || keys.length > 64) throw Error("1–64 columns");
      const a = (
        await c.query(
          "SELECT count(*) AS n," +
            keys.map((k, i) => "count(" + quote(k) + ") AS n" + i).join(",") +
            " FROM sample",
        )
      ).toArray()[0];
      if (Number(a.n) > 100000) throw Error("100,000 rows maximum");
      const p = summary.map((v, i) => [
        keys[i],
        String(v.column_type),
        String(Number(a.n) - Number(a["n" + i])),
      ]);
      target(keys.find((k) => /^(churn|label|target|outcome)$/i.test(k)) || "");
      fields(keys);
      stats(p);
      metric(
        file
          ? p.find((v) => /INT|DOUBLE|FLOAT|DECIMAL/.test(v[1]))?.[0] || keys[0]
          : "mobile",
      );
      group(keys[0]);
      const schema = p.map((r) => r.slice(0, 2).join("/"));
      if (prior.length)
        diff(
          "+" +
            schema.filter((k) => !prior.includes(k)).length +
            " / −" +
            prior.filter((k) => !schema.includes(k)).length,
        );
      track([
        ext.toUpperCase() + " · " + num(bytes) + " B",
        String(a.n) + " × " + keys.length,
        "NULL · " + p.reduce((s, r) => s + Number(r[2]), 0),
      ]);
      await run(file ? "SELECT * FROM sample LIMIT 50" : sql0, session, keys);
    } catch (e) {
      db?.terminate();
      engine.current = null;
      info(String(e).slice(0, 260));
    } finally {
      set(false);
    }
  }
  function build(op = method, m = measure, d = dimension) {
    const aggregate = op + "(" + quote(m) + ")";
    return (
      "SELECT " +
      quote(d) +
      ", " +
      aggregate +
      " FROM sample " +
      (omit ? "WHERE " + quote(m) + " IS NOT NULL " : "") +
      "GROUP BY 1 ORDER BY 2 DESC LIMIT 20"
    );
  }
  function plan() {
    const s = question.toLowerCase();
    const match = cols
      .filter((c) => s.includes(c.toLowerCase()))
      .sort((a, b) => b.length - a.length);
    const m =
      match.find((k) =>
        /INT|DOUBLE|FLOAT|DECIMAL/.test(profile[cols.indexOf(k)][1]),
      ) || measure;
    const d = match.find((k) => k !== m) || dimension;
    const op = /sum|total|مجموع/.test(s)
      ? "SUM"
      : /count|عدد/.test(s)
        ? "COUNT"
        : /highest|max|أعلى/.test(s)
          ? "MAX"
          : /lowest|min|أدنى/.test(s)
            ? "MIN"
            : "AVG";
    metric(m);
    group(d);
    choose(op);
    write(build(op, m, d));
  }
  async function slides() {
    const { default: P } = await import("pptxgenjs");
    const ppt = new P();
    for (const [i, section] of [
      audit.join(" → "),
      history[0],
      ...(analysis
        ? [
            "Held-out Brier · " +
              analysis.label +
              " · n = " +
              analysis.test +
              "\n" +
              analysis.report
                .map((r) => r.name + " " + r.brier.toFixed(4))
                .join("\n"),
          ]
        : []),
      ...Array.from(
        { length: Math.ceil(Math.min(30, dataRows.length) / 10) },
        (_, k) =>
          dataRows
            .slice(k * 10, k * 10 + 10)
            .map((row) => row.slice(0, 4).join("  ·  ").slice(0, 76))
            .join("\n"),
      ),
    ].entries()) {
      const slide = ppt.addSlide();
      slide.background = { color: "071D36" };
      slide.addText(
        [
          "GulfSignal / Data",
          "Analytical query",
          header.slice(0, 4).join(" · ").slice(0, 70),
        ][Math.min(2, i)],
        { x: 0.55, y: 0.5, w: 9, h: 0.7, color: "59DCCA", fontSize: 19 },
      );
      slide.addText(section, {
        x: 0.55,
        y: 1.45,
        w: 9,
        h: 3.7,
        fontSize: 14,
        fit: "shrink",
        color: "FFFFFF",
        valign: "top",
      });
    }
    await ppt.writeFile({ fileName: "GulfSignal-analysis.pptx" });
  }
  const magnitudes = dataRows
    .slice(0, 10)
    .map((a) => Number(a.at(-1)?.replaceAll(",", "")));
  return (
    <>
      <section className="card">
        <h2>{t("Local analytical database", "قاعدة البيانات التحليلية")}</h2>
        <p>
          {t(
            "DuckDB runs here in a worker. Use de-identified files only. The first load downloads the database engine. Up to 12 MB, 64 fields and 100,000 rows.",
            "تعمل قاعدة البيانات محلياً. استخدم ملفات مجهولة الهوية فقط.",
          )}
        </p>
        <div className="flex5">
          <button className="primary" disabled={busy} onClick={() => load()}>
            {t("Load world panel", "تحميل بيانات العالم")}
          </button>
          <input
            aria-label="Import table"
            type="file"
            disabled={busy}
            accept=".csv,.parquet,.arrow,.ipc"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) load(f);
              e.target.value = "";
            }}
          />
          {cols.length > 0 && (
            <button disabled={busy} onClick={clear}>
              {t("Clear database", "مسح البيانات")}
            </button>
          )}
        </div>
        <p role="status">{msg}</p>
        {cols.length > 0 && (
          <>
            <Stats
              values={[
                [t("Source", "المصدر"), audit[0]],
                ["Shape", audit[1]],
                ["Quality", audit[2]],
                ["Schema Δ", changed || "—"],
              ]}
            />
            <details>
              <summary>
                {t("Schema and missing values", "المخطط والقيم المفقودة")}
              </summary>
              {profile.map((a) => (
                <p key={a[0]}>{a.join(" · ")}</p>
              ))}
            </details>
          </>
        )}
      </section>
      {cols.length > 0 && (
        <section className="card">
          <h2>{t("Build a query", "إنشاء الاستعلام")}</h2>
          <div className="flex5">
            <input
              className="ask5"
              aria-label="Analysis request"
              value={question}
              placeholder="Average mobile by market"
              onChange={(e) => ask(e.target.value)}
            />
            <button onClick={plan}>{t("Draft SQL", "صياغة SQL")}</button>
          </div>
          <div className="flex5">
            <select
              aria-label="Aggregate"
              value={method}
              onChange={(e) => choose(e.target.value)}
            >
              {["AVG", "COUNT", "SUM", "MIN", "MAX", "MEDIAN"].map((a) => (
                <option key={a}>{a}</option>
              ))}
            </select>
            {[
              [measure, metric],
              [dimension, group],
            ].map(([v, fn], i) => (
              <select
                key={i}
                aria-label={i ? "Group" : "Measure"}
                value={String(v)}
                onChange={(e) => (fn as typeof metric)(e.target.value)}
              >
                {cols.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            ))}
            <button aria-pressed={omit} onClick={() => drop(!omit)}>
              {omit ? "Skip NULL" : "Keep NULL"}
            </button>
            <button onClick={() => write(build())}>
              {t("Preview", "معاينة")}
            </button>
          </div>
          {numeric.length > 1 && (
            <details>
              <summary>
                {t("Compare local models", "مقارنة النماذج محلياً")}
              </summary>
              <p>
                {t(
                  "Choose a binary 0/1 outcome. The first 5,000 source rows are shuffled and split 75/25. Up to twelve numeric inputs. Training means fill missing fields. Check for indirect leakage and time ordering before interpreting.",
                  "اختر هدفاً ثنائياً. نقسم أول ٥٠٠٠ صف عشوائياً ونستخدم متوسطات التدريب للحقول الناقصة.",
                )}
              </p>
              <div className="flex5">
                <select
                  aria-label="Binary outcome"
                  value={label}
                  onChange={(e) => {
                    target(e.target.value);
                    report(null);
                  }}
                >
                  <option value="">0 / 1</option>
                  {numeric.map((k) => (
                    <option key={k}>{k}</option>
                  ))}
                </select>
                <button disabled={!label || busy} onClick={study}>
                  {t("Fit and compare", "تدريب ومقارنة")}
                </button>
              </div>
              {analysis && (
                <>
                  <p>
                    {analysis.features.join(" + ")} → {analysis.label} ·{" "}
                    {analysis.train} / {analysis.test} · NULL {analysis.missing}
                  </p>
                  {analysis.report.map((m) => (
                    <p key={m.name}>
                      {m.name} · Brier {m.brier.toFixed(4)} · Top 20% event rate{" "}
                      {num(m.top * 100)}%
                    </p>
                  ))}
                  <small>
                    {t(
                      "Ranked on this holdout. Confirm with a fresh sample. The presentation includes this comparison.",
                      "النتائج استكشافية فقط.",
                    )}
                  </small>
                </>
              )}
            </details>
          )}
          <textarea
            aria-label="SQL"
            value={q}
            onChange={(e) => write(e.target.value)}
            dir="ltr"
          />
          <div className="flex5">
            <button className="primary" disabled={busy} onClick={() => run(q)}>
              {t("Run SQL", "تشغيل SQL")}
            </button>
            {history.length > 0 && (
              <select
                aria-label="History"
                value={history.includes(q) ? q : ""}
                onChange={(e) => write(e.target.value)}
              >
                <option value="" disabled>
                  History
                </option>
                {history.map((s) => (
                  <option key={s} value={s}>
                    {s.slice(0, 55)}
                  </option>
                ))}
              </select>
            )}
          </div>
          <small>
            {t(
              "SELECT from sample only. Maximum 500 rows. Exports use the last successful result.",
              "استعلام قراءة فقط. الحد الأقصى ٥٠٠ صف.",
            )}
          </small>
          {header.length > 0 && (
            <>
              <p className="panel5" dir="ltr">
                {audit[0]} → sample → {history[0]} → Arrow
              </p>
              {header.length === 2 &&
                magnitudes.length > 0 &&
                magnitudes.every((n) => Number.isFinite(n) && n >= 0) &&
                magnitudes.map((n, i) => (
                  <div className="bar5" key={i}>
                    <span>{dataRows[i][0]}</span>
                    <i>
                      <i
                        style={{
                          width: (100 * n) / Math.max(...magnitudes, 1) + "%",
                        }}
                      />
                    </i>
                    <b>{num(n)}</b>
                  </div>
                ))}
              <div className="flex5">
                <button
                  onClick={() =>
                    ipc.current &&
                    download(
                      "analysis.arrow",
                      new Blob([new Uint8Array(ipc.current)]),
                    )
                  }
                >
                  Arrow IPC
                </button>
                <button
                  disabled={busy}
                  onClick={async () => {
                    try {
                      const s = engine.current!;
                      await s.c.query(
                        "COPY (SELECT * FROM (" +
                          history[0] +
                          ") AS export_rows LIMIT 500) TO 'analysis.parquet' (FORMAT PARQUET)",
                      );
                      download(
                        "analysis.parquet",
                        new Blob([
                          new Uint8Array(
                            await s.db.copyFileToBuffer("analysis.parquet"),
                          ),
                        ]),
                      );
                    } catch (e) {
                      info(String(e));
                    }
                  }}
                >
                  Parquet
                </button>
                <button onClick={slides}>PowerPoint · 30 × 4</button>
              </div>
              <div className="sheet5">
                <table>
                  <thead>
                    <tr>
                      {header.map((v, j) => (
                        <th key={j}>{v}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {dataRows.map((r, i) => (
                      <tr key={i}>
                        {r.map((v, j) => (
                          <td key={j}>{v}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>
      )}
    </>
  );
}
