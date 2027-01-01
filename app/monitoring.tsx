"use client";
import { useState } from "react";
import { num, pct, download, useT } from "./common";
import Papa from "papaparse";
type Scored = { row: number; risk: number; cluster: number; review: boolean };
export function MonitorOutcomes({
  rows,
  headers,
  records,
}: {
  rows: Scored[];
  headers: string[];
  records: string[][];
}) {
  const t = useT(),
    [field, choose] = useState(""),
    [date, time] = useState(""),
    [threshold, set] = useState(50);
  const index = headers.indexOf(field),
    when = headers.indexOf(date);
  const aggregate = new Map<string, { p: number; y: number }[]>();
  let invalid = 0;
  for (const r of rows) {
    const row = records[r.row - 1],
      label = row[index]?.trim().toLowerCase(),
      month = when < 0 ? "All" : row[when].trim().slice(0, 7);
    if (
      !["yes", "no", "1", "0"].includes(label) ||
      (when >= 0 && !/^\d{4}-(0[1-9]|1[0-2])$/.test(month))
    ) {
      invalid++;
      continue;
    }
    const bucket = aggregate.get(month) || [];
    bucket.push({ p: r.risk, y: Number(label === "1" || label === "yes") });
    aggregate.set(month, bucket);
  }
  const table = [...aggregate.keys()].sort().map((period) => {
    const a = aggregate.get(period)!,
      n = a.length;
    const avg = (f: (p: number, y: number) => number) =>
      a.reduce((s, r) => s + f(r.p, r.y), 0) / n;
    const actual = avg((_, y) => y),
      mean = avg((p) => p);
    return {
      period,
      n,
      actual,
      mean,
      delta: mean - actual,
      brier: avg((p, y) => (p - y) ** 2),
      errors: avg((p, y) => Number(Number(p >= threshold / 100) !== y)),
      cut: threshold,
    };
  });
  const flags = rows.filter((o) => o.review).length;
  const msg = [
    t("Local sample scoring report", "تقرير التقييم المحلي"),
    t("Compatible records", "سجلات متوافقة") + " · " + num(rows.length),
    t("Review before use", "مراجعة مطلوبة") + " · " + flags,
    t("Mean predicted score", "متوسط الدرجة") +
      " · " +
      pct(rows.reduce((s, r) => s + r.risk, 0) / rows.length),
    ...Array.from(
      { length: 4 },
      (_, i) =>
        t("Cluster", "المجموعة") +
        " " +
        (i + 1) +
        " · " +
        rows.filter((r) => r.cluster === i + 1).length,
    ),
  ];
  return (
    <section>
      <h3>{msg[0]}</h3>
      <p>{msg.slice(1, 4).join(" / ")}</p>
      {msg.slice(4).map((s, i) => (
        <div className="stack3" key={i}>
          {s}
          <div className="track3" style={{ flex: 1 }}>
            <div
              style={{
                width: pct(
                  rows.filter((r) => r.cluster === i + 1).length / rows.length,
                ),
              }}
            />
          </div>
        </div>
      ))}
      <p>
        {t(
          "Review flags indicate unusual inputs. Exclude them from automated shortlists. Use later observed outcomes for monitoring. Same-row labels alone cannot establish future performance.",
          "تشير علامات المراجعة إلى مدخلات غير مألوفة. استبعدها من القوائم التلقائية. راقب النتائج اللاحقة لقياس الأداء.",
        )}
      </p>
      <div className="toolbar">
        <button
          onClick={() =>
            download(
              "profile-summary.txt",
              new Blob([msg.join("\n")], { type: "text/plain" }),
            )
          }
        >
          {t("Download summary", "تصدير الملخص")}
        </button>
        <button
          disabled={rows.length === flags}
          onClick={() =>
            download(
              "shortlist.csv",
              Papa.unparse(
                rows.filter((r) => !r.review).sort((a, b) => b.risk - a.risk),
              ),
            )
          }
        >
          {t("Export reviewed-range shortlist", "تصدير القائمة ضمن النطاق")}
        </button>
      </div>
      <div className="grid">
        {[
          t("Observed outcome (0/1, Yes/No)", "نتيجة المغادرة الفعلية"),
          t("Observation month (YYYY-MM)", "شهر الرصد"),
        ].map((k, i) => (
          <label key={k}>
            {k}
            <select
              value={i ? date : field}
              onChange={(e) =>
                i ? time(e.target.value) : choose(e.target.value)
              }
            >
              <option value="">—</option>
              {headers.map((h) => (
                <option key={h}>{h}</option>
              ))}
            </select>
          </label>
        ))}
        <label>
          {t("Threshold", "العتبة")} · {threshold}%
          <input
            type="range"
            min="1"
            max="99"
            value={threshold}
            onChange={(e) => set(+e.target.value)}
          />
        </label>
      </div>
      {field && (
        <>
          <p>
            {invalid}{" "}
            {t(
              "rows excluded for missing or invalid labels or dates",
              "سجل مستبعد لعدم صلاحية النتيجة أو التاريخ",
            )}
          </p>
          <div className="scroll3">
            <table>
              <thead>
                <tr>
                  {[
                    t("Period", "الفترة"),
                    "n",
                    t("Observed", "فعلي"),
                    t("Mean score", "متوسط الدرجة"),
                    t("Gap", "الفجوة"),
                    "Brier",
                    t("Error rate", "معدل الخطأ"),
                  ].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {table.map((r) => (
                  <tr key={r.period}>
                    <td>{r.period}</td>
                    <td>{r.n}</td>
                    <td>{pct(r.actual)}</td>
                    <td>{pct(r.mean)}</td>
                    <td>{pct(r.delta)}</td>
                    <td>{r.brier.toFixed(4)}</td>
                    <td>{pct(r.errors)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button
            disabled={!table.length}
            onClick={() => download("outcomes.csv", Papa.unparse(table))}
          >
            {t("Export monitoring", "تصدير المراقبة")}
          </button>
        </>
      )}
    </section>
  );
}
