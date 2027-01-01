import { ForecastRange } from "./evidence";
import { plans } from "../lib/plans";
import { passList } from "../lib/passes";
import Papa from "papaparse";
import { download } from "./common";
import { useState } from "react";
import { ArrowUpRight } from "lucide-react";
import {
  codes,
  Code,
  markets,
  networks,
  tariffs,
  commercial,
  presentation,
} from "../lib/catalog";
import { Country, Flag, useT, compact, num, Field, Metric } from "./common";
import data from "../lib/market.json";
import model from "../lib/model.json";
type Props = { code: Code; pick: (c: Code) => void };
export function Directory({ code, pick }: Props) {
  const t = useT(),
    [q, search] = useState(
      () => new URLSearchParams(location.hash.split("?")[1]).get("brand") || "",
    ),
    [all, toggle] = useState(!location.hash.includes("?market="));
  const directory = (all ? codes : [code]).flatMap((c) =>
    networks[c]
      .filter(([name]) => name.toLowerCase().includes(q.trim().toLowerCase()))
      .map(([name, url, type]) => ({
        c,
        name,
        url,
        type,
        offers: plans.filter((p) => p.c === c && p.brand === name).length,
        passes: passList
          .filter((p) => p.c === c && p.name.startsWith(name + " ·"))
          .reduce((sum, p) => sum + p.items.length, 0),
      })),
  );
  const list = directory.map(({ c, name, url, type, offers, passes }) => (
    <a key={c + name} className="card" href={"https://" + url}>
      <div className="row">
        <Flag c={c} />
        {t(markets[c][0], markets[c][1])}
        <ArrowUpRight size={16} className="end" />
      </div>
      <h3>{name}</h3>
      <small>
        {type
          ? t(type, type === "Virtual" ? "افتراضي" : "رقمي")
          : t("Network operator", "مشغل شبكة")}{" "}
        · {url}
      </small>
      <p>
        {offers} {t("offers", "عروض")} · {passes}{" "}
        {t("roaming passes", "باقات تجوال")}
      </p>
    </a>
  ));
  return (
    <>
      <div className="toolbar">
        <button
          disabled={!directory.length}
          onClick={() =>
            download(
              "gcc-directory.csv",
              Papa.unparse(
                directory.map((r) => ({
                  market: r.c,
                  provider: r.name,
                  website: "https://" + r.url,
                  category: r.type || "Network operator",
                  offers: r.offers,
                  roaming_passes: r.passes,
                  regulator: markets[r.c][3],
                  regulator_site: markets[r.c][4],
                })),
                { escapeFormulae: true },
              ),
            )
          }
        >
          {t("Directory CSV ↓", "ملف الدليل ↓")}
        </button>
        <input
          type="search"
          placeholder={t("Search brands", "بحث")}
          aria-label="Search"
          value={q}
          onChange={(e) => search(e.target.value)}
        />
        <Country
          code={code}
          onChange={(c) => {
            pick(c);
            toggle(false);
          }}
        />
        <button onClick={() => toggle(!all)}>
          {all
            ? t("Filter by market", "تصفية حسب السوق")
            : t("All markets", "كل الأسواق")}
        </button>
      </div>
      <section>
        <h3>
          {t("Ooredoo · FY 2025 commercial comparison", "أوريدو · مقارنة ٢٠٢٥")}
        </h3>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  t("Operator market", "السوق"),
                  t("Mobile churn", "مغادرة الجوال"),
                  t("Fixed churn", "مغادرة الثابت"),
                  "NPS",
                  t("Postpaid share", "حصة المفوتر"),
                ].map((v) => (
                  <th key={v}>{v}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {codes
                .filter((c) => commercial[c])
                .map((c) => (
                  <tr key={c}>
                    <td>
                      <Flag c={c} />
                      {t(markets[c][0], markets[c][1])}
                    </td>
                    {commercial[c]?.map((v, i) => (
                      <td key={i}>
                        {v}
                        {i !== 2 ? "%" : ""}
                      </td>
                    ))}
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
        <a href={presentation}>
          {t("Investor report, p. 34", "تقرير المستثمرين")}
        </a>{" "}
        ·{" "}
        {t(
          "Reported group metrics. Churn period as published, no annualization.",
          "مؤشرات المجموعة المنشورة دون تحويل سنوي.",
        )}
      </section>
      <p>
        {list.length}{" "}
        {t(
          "directory entries · Includes digital and virtual brands. Counts cover the published sample. Use the regulator links in Sources for licensing information. Check availability with each provider.",
          "إدخالات تشمل العلامات الرقمية والافتراضية. تحقق من التوفر لدى المشغل.",
        )}
      </p>
      <div className="grid three">{list}</div>
    </>
  );
}
export function Forecast({ code, pick }: Props) {
  const t = useT(),
    rows = data.studies[code],
    future = rows.at(-1)!,
    test = rows.slice(0, -1);
  const methods = ["previous", "trend", "transfer"] as const;
  const names = [
    t("Previous year", "السنة السابقة"),
    t("3-year trend", "اتجاه ثلاث سنوات"),
    t("Cross-market Ridge", "انحدار الأسواق"),
  ];
  return (
    <>
      <div className="studio3">
        <ForecastRange key={code} code={code} />
      </div>
      <div className="toolbar">
        <Country code={code} onChange={pick} />
        {t(
          "2026 mobile subscriptions · Experimental estimates",
          "تقديرات تجريبية لاشتراكات الهاتف ٢٠٢٦",
        )}
      </div>
      <div className="grid three">
        {methods.map((k, i) => (
          <Metric
            key={k}
            title={names[i]}
            value={compact(future[k])}
            note={
              "2018–25 MAE · " +
              compact(
                test.reduce((s, r) => s + Math.abs(r.actual! - r[k]), 0) /
                  test.length,
              )
            }
          />
        ))}
      </div>
      <section>
        <h3>
          {t(
            "Would a model trained elsewhere transfer?",
            "هل ينجح نموذج الأسواق الأخرى؟",
          )}
        </h3>
        <p>
          {t(
            "Each forecast uses only prior years. Ridge learns from three annual log growth rates in the other five markets, then uses this country's history for prediction. The trend extrapolates the average yearly change. Lower mean absolute error (MAE) is better.",
            "يتعلم النموذج من نمو الأسواق الخمسة الأخرى ويستخدم تاريخ البلد للتنبؤ. كلما انخفض متوسط الخطأ المطلق كان الأداء أفضل.",
          )}
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[t("Year", "السنة"), t("Observed", "فعلي"), ...names].map(
                  (s) => (
                    <th key={s}>{s}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.year}>
                  <td>{r.year}</td>
                  <td>{r.actual ? num(r.actual) : "—"}</td>
                  {methods.map((k) => (
                    <td key={k}>{num(r[k])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <small>
          {t(
            "Eight backtests on a revised snapshot. Subscription counts reflect reporting changes as well as demand.",
            "ثمانية اختبارات تاريخية على بيانات قابلة للمراجعة.",
          )}
        </small>
      </section>
    </>
  );
}
export function Sources() {
  const t = useT();
  return (
    <>
      <section>
        <h3>{t("GCC market series", "بيانات الأسواق")}</h3>
        <p>
          {t(
            "World Development Indicators · ITU via World Bank for telecommunications, World Bank population series. Annual observations 2000–2025, filtered to six economies. Totals are sums. Forecasts are independent calculations.",
            "مؤشرات التنمية العالمية وبيانات الاتحاد الدولي للاتصالات عبر البنك الدولي من ٢٠٠٠ إلى ٢٠٢٥. التوقعات حسابات مستقلة.",
          )}{" "}
          <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
        </p>
        {data.sources.map((s, i) => (
          <div key={s.id} className="entry">
            <a href={"https://data.worldbank.org/indicator/" + s.id}>
              {
                [
                  "Mobile subscriptions",
                  "Fixed broadband",
                  "Mobile per 100",
                  "Internet use",
                  "Population",
                ][i]
              }
            </a>
            <span>{s.id}</span>
            <small>{s.updated}</small>
          </div>
        ))}
        <p>
          Natural Earth ·{" "}
          <a href="https://github.com/topojson/world-atlas">
            World Atlas 1:50m
          </a>{" "}
          ·{" "}
          {t(
            "Generalized boundaries for navigation only.",
            "حدود تقريبية لأغراض التنقل.",
          )}
        </p>
      </section>
      <section>
        <h3>{t("Regulators & tariffs", "الهيئات والباقات")}</h3>
        {codes.map((c) => (
          <div className="entry" key={c}>
            <strong>{t(markets[c][0], markets[c][1])}</strong>
            <a href={markets[c][4]}>{markets[c][3]} ↗</a>
            <a href={tariffs[c][1]}>{tariffs[c][0]} ↗</a>
          </div>
        ))}
        <p>
          <a href="#coverage">
            {t(
              "UN / ITU network data and attribution",
              "بيانات الشبكات ومصادرها",
            )}
          </a>{" "}
          · <a href="#plans">{t("All offer sources", "مصادر الباقات")}</a> ·{" "}
          <a href={presentation}>Ooredoo FY 2025 · 34</a>
        </p>
      </section>
      <section>
        <h3>{t("Customer research", "أبحاث العملاء")}</h3>
        <p>
          {t(
            "7,043 records from the repository's Telco sample. No GCC subscriber records or carrier-specific outcomes. Random holdouts cannot establish future performance.",
            "عينة من ٧٠٤٣ سجلاً بلا بيانات فردية خليجية. التقسيم العشوائي لا يقيس الأداء المستقبلي.",
          )}
        </p>
        <a href="https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113">
          IBM · Telco customer churn
        </a>
        <p className="hash">SHA-256 (LF) · {model.digest}</p>
      </section>
    </>
  );
}
