import { evidence, evidenceCsv, archiveURL } from "../lib/evidence";
import { applyReport } from "../lib/feed";
import { Disclosures } from "./disclosures";
import { useState } from "react";
import { ArrowUpRight, Check, Download } from "lucide-react";
import {
  Code,
  codes,
  markets,
  networks,
  commercial,
  presentation,
} from "../lib/catalog";
import { plans, shortlist, Plan } from "../lib/plans";
import coverage from "../lib/coverage.json";
import { useT, Country, Flag, Field, num, download } from "./common";
type Props = { code: Code; pick: (c: Code) => void };
type Reach = [Code, number, number, number, string, string, string[]];
const reach = coverage.rows as Reach[];
export function Coverage({ code, pick }: Props) {
  const t = useT(),
    [tech, choose] = useState(5),
    [year, select] = useState(2024);
  const series = reach.filter((r) => r[2] === tech);
  const years = Array.from(new Set(series.map((r) => r[1]))).sort(
    (a, b) => b - a,
  );
  const active = years.includes(year) ? year : years[0];
  const values = series.filter((r) => r[1] === active);
  return (
    <>
      <div className="toolbar">
        <div className="choices">
          {[2, 3, 4, 5].map((g) => (
            <button key={g} aria-pressed={tech === g} onClick={() => choose(g)}>
              {g}G
            </button>
          ))}
        </div>
        <select
          aria-label={t("Coverage year", "سنة التغطية")}
          value={active}
          onChange={(e) => select(+e.target.value)}
        >
          {years.map((y) => (
            <option key={y}>{y}</option>
          ))}
        </select>
        <button
          className="end"
          onClick={() =>
            download(
              "network-reach.csv",
              [
                "iso,year,technology,population_percent,nature",
                ...reach.map((r) => [...r.slice(0, 4), r[5]].join(",")),
              ].join("\n"),
            )
          }
        >
          <Download size={16} />
          CSV
        </button>
      </div>
      <section>
        <h3>
          {t("Population within signal range", "السكان ضمن نطاق الإشارة")} ·{" "}
          {tech}G · {active}
        </h3>
        <p>
          {t(
            "Population coverage measures availability. It cannot tell you how many people subscribe, how fast their service is, or which operator serves a street.",
            "تقيس التغطية توافر الإشارة للسكان دون تحديد عدد المشتركين أو سرعة الخدمة أو المشغل في شارع معين.",
          )}
        </p>
        {codes.map((c) => {
          const v = values.find((r) => r[0] === c);
          return (
            <button
              key={c}
              className="barrow"
              aria-pressed={code === c}
              onClick={() => pick(c)}
            >
              <span>
                <Flag c={c} />
                {t(markets[c][0], markets[c][1])}
              </span>
              <i>{v && <b style={{ width: v[3] + "%" }} />}</i>
              <strong>{v ? num(v[3]) + "%" : "—"}</strong>
            </button>
          );
        })}
        <p>
          {t(
            "Missing years are left blank. Select a row to inspect the original source.",
            "تُترك السنوات المفقودة فارغة. اختر صفاً لعرض المصدر.",
          )}
        </p>
      </section>
      <section>
        <div className="row">
          <h3>
            {t("Coverage history", "تاريخ التغطية")} · {tech}G
          </h3>
          <Country code={code} onChange={pick} />
        </div>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  t("Year", "العام"),
                  t("Coverage", "التغطية"),
                  t("Source", "المصدر"),
                  t("Notes", "ملاحظات"),
                ].map((x) => (
                  <th key={x}>{x}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {series
                .filter((r) => r[0] === code)
                .reverse()
                .map((r) => (
                  <tr key={r[1]}>
                    <td>{r[1]}</td>
                    <td>{num(r[3])}%</td>
                    <td>{r[4]}</td>
                    <td>
                      {r[5] === "E" ? t("Estimated", "تقديري") : ""}{" "}
                      {r[6].join(" ")}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
        <a href={coverage.url}>UN SDG 9.c.1</a> ·{" "}
        {t(
          "Adapted from ITU and national authorities. Coverage extract only",
          "بيانات مقتبسة من الاتحاد الدولي للاتصالات والهيئات الوطنية. للتغطية فقط",
        )}{" "}
        ·{" "}
        <a href="https://creativecommons.org/licenses/by-nc-sa/3.0/igo/">
          CC BY-NC-SA 3.0 IGO
        </a>{" "}
        · <a href="https://datahub.itu.int/about/">ITU</a>
      </section>
    </>
  );
}
const schedule =
  "https://www.ooredoo.com/wp-content/uploads/2026/02/Supplementary-Schedules-12M-2025.pdf#page=4";
const zain = "https://zain.com/SR2025/16-customer-base/";
const du =
  "https://investors.du.ae/static-files/7a7c0da7-a9d0-4606-a3ee-41fa446cee98#page=18";
const profile: Record<string, [number, string, string, string, string?]> = {
  "ARE-du": [9704000, "mobile", "65 AED", du],
  "KWT-Zain": [2600000, "active", "—", zain],
  "SAU-Zain": [8100000, "active", "—", zain],
  "KWT-Ooredoo": [2926221, "total", "65.5 QAR", schedule],
  "QAT-Ooredoo": [2978893, "total", "106.7 QAR", schedule],
  "OMN-Ooredoo": [2915445, "total", "37.8 QAR", schedule],
};
const all = codes.flatMap((c) =>
  networks[c].map(([name, url, kind]) => ({
    c,
    name,
    url,
    kind,
    id: c + "-" + name,
  })),
);
export function Compare() {
  const t = useT();
  const [selected, change] = useState([
    "QAT-Ooredoo",
    "OMN-Ooredoo",
    "KWT-Ooredoo",
    "ARE-du",
  ]);
  const shown = selected.map((id) => all.find((a) => a.id === id)!);
  const metrics = [
    t("Published base · Dec 2025", "القاعدة المعلنة · ديسمبر ٢٠٢٥"),
    t("Customer definition", "تعريف العملاء"),
    t("Q4 ARPU", "الإيراد لكل مستخدم"),
    t("Mobile churn", "مغادرة الجوال"),
    t("Fixed churn", "مغادرة الثابت"),
    "NPS",
    t("Postpaid share", "حصة المفوتر"),
    t("Offers in sample", "العروض في العينة"),
    t("Reports", "التقارير"),
  ];
  return (
    <>
      <section>
        <h3>{t("Choose up to four providers", "قارن حتى أربع شركات")}</h3>
        <div className="grid fields">
          {selected.map((id, i) => (
            <label key={i}>
              {t("Provider", "المشغل")} {i + 1}
              <select
                value={id}
                onChange={(e) =>
                  change(selected.map((v, k) => (k === i ? e.target.value : v)))
                }
              >
                {all.map((a) => (
                  <option
                    value={a.id}
                    key={a.id}
                    disabled={a.id !== id && selected.includes(a.id)}
                  >
                    {a.c} · {a.name}
                  </option>
                ))}
              </select>
            </label>
          ))}
        </div>
        <div className="choices">
          <button
            disabled={selected.length === 4}
            onClick={() =>
              change([
                ...selected,
                all.find((a) => !selected.includes(a.id))!.id,
              ])
            }
          >
            + {t("Add", "إضافة")}
          </button>
          <button
            disabled={selected.length === 2}
            onClick={() => change(selected.slice(0, -1))}
          >
            − {t("Remove", "حذف")}
          </button>
        </div>
      </section>
      <section>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>FY 2025</th>
                {shown.map((a) => (
                  <th key={a.id}>
                    <Flag c={a.c} />
                    <a href={"https://" + a.url}>
                      {a.name} <ArrowUpRight size={13} />
                    </a>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {metrics.map((label, i) => (
                <tr key={label}>
                  <td>{label}</td>
                  {shown.map((a) => {
                    const p = profile[a.id],
                      m = a.name === "Ooredoo" ? commercial[a.c] : undefined;
                    const type =
                      p?.[1] === "active"
                        ? t("Active · rounded", "نشط · مقرب")
                        : p?.[1] === "mobile"
                          ? t("Mobile", "جوال")
                          : t("Total · mixed services", "إجمالي الخدمات");
                    const cells = [
                      p ? num(p[0]) : "—",
                      p ? type : "—",
                      p?.[2] ?? "—",
                      ...[0, 1, 2, 3].map((j) =>
                        m ? m[j] + (j === 2 ? "" : "%") : "—",
                      ),
                      plans.filter((v) => v.c === a.c && v.brand === a.name)
                        .length,
                      p ? (
                        <>
                          <a href={p[3]}>{t("Report", "تقرير")}</a>
                          {m && (
                            <>
                              {" "}
                              · <a href={presentation}>KPI</a>
                            </>
                          )}
                        </>
                      ) : (
                        "—"
                      ),
                    ];
                    return <td key={a.id}>{cells[i]}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <small>
          {t(
            "A dash means no verified figure here. Base definitions and reporting periods differ. Ooredoo reports blended ARPU in QAR. du reports mobile ARPU in AED. No conversion or ranking is applied.",
            "الشرطة تعني غياب رقم موثق. تختلف التعريفات والفترات. تعرض أوريدو الإيراد بالريال القطري ودو بالدرهم. لم تُحول العملات.",
          )}
        </small>
      </section>
      <Disclosures />
    </>
  );
}
function localTerms(s: string) {
  return s
    .replace("Postpaid", "مفوتر")
    .replace("12 months", "١٢ شهراً")
    .replace("excl. VAT", "قبل الضريبة")
    .replace("no contract", "دون عقد")
    .replace("Local minutes only", "دقائق محلية فقط")
    .replace("Local minutes", "دقائق محلية")
    .replace("Online offers", "عرض إلكتروني")
    .replace("Tourist SIM only", "للزائر فقط")
    .replace("Data only", "بيانات فقط")
    .replace("Data add-on", "إضافة بيانات")
    .replace("VAT on recharge", "ضريبة عند الشحن")
    .replace("VAT included", "شامل الضريبة")
    .replace("Flexi minutes", "دقائق مرنة")
    .replace("Flexi", "مرنة")
    .replace("VAT excluded", "ضريبة غير مشمولة")
    .replace("Base allowances", "مخصصات أساسية")
    .replace("excludes social data", "دون بيانات التواصل الاجتماعي")
    .replace("excludes bonus data", "دون بيانات المكافأة")
    .replace("Fair use applies", "تطبق سياسة الاستخدام العادل")
    .replace("monthly", "شهري")
    .replace("days", "يوم");
}
export function Finder({ code, pick }: Props) {
  const t = useT(),
    [kind, K] = useState("all"),
    [b, B] = useState(0),
    [g, G] = useState(0),
    [m, M] = useState(0),
    [d, D] = useState(28),
    [visitor, V] = useState(false),
    [brand, F] = useState(() => {
      const b = new URLSearchParams(location.hash.split("?")[1]).get("brand");
      return plans.some((p) => p.c === code && p.brand === b) ? b! : "";
    }),
    [cart, C] = useState<Plan[]>([]),
    [sort, S] = useState("price");
  const [quotes, update] = useState<Plan[]>([]);

  const [feed, replace] = useState<ReturnType<typeof applyReport>>();
  const [checking, lock] = useState(false);
  const [failed, fail] = useState(false);
  const published = feed?.offers ?? plans;
  const [onlyExtracted, limit] = useState(false);
  const catalogue =
    feed && onlyExtracted
      ? published.filter((_, i) => feed.extracted.has(i))
      : [...quotes, ...published];
  const breakdown = codes.map((c) => ({
    c,
    all: plans.filter((p) => p.c === c).length,
    parsed: plans.filter((p, i) => p.c === c && feed?.extracted.has(i)).length,
  }));
  async function refresh() {
    lock(true);
    limit(false);
    F("");
    fail(false);
    try {
      const response = await fetch(
        "https://raw.githubusercontent.com/MODRIC1009/Telecom-Churn-Prediction/main/data/tariffs.json",
        {
          credentials: "omit",
          cache: "no-store",
          referrerPolicy: "no-referrer",
          signal: AbortSignal.timeout(15000),
        },
      );
      if (!response.ok) throw Error();
      replace(applyReport(await response.json()));
      C([]);
    } catch {
      fail(true);
      replace(undefined);
      C([]);
    } finally {
      lock(false);
    }
  }

  const manual = evidence.filter((x) => x.method === "Manual").length;
  const machine = evidence.filter(
    (x) => x.method === "PDF" || x.method === "HTML",
  ).length;
  const list = shortlist(code, b, g, m, d, visitor, catalogue).filter(
    (p) =>
      (!brand || p.brand === brand) &&
      (kind === "all" ||
        kind ===
          (p.detail.startsWith("Postpaid")
            ? "post"
            : p.minutes === 0
              ? "data"
              : "voice")),
  );
  if (sort === "unit") list.sort((a, b) => a.price / a.gb - b.price / b.gb);
  if (sort === "annual")
    list.sort(
      (a, b) => Number(a.visitor) - Number(b.visitor) || a.annual - b.annual,
    );
  const unit = markets[code][2];
  const cols = [
    t("Provider & package", "المشغل والباقة"),
    unit,
    "GB",
    t("Minutes", "الدقائق"),
    t("Validity", "المدة"),
    unit + "/GB",
    t("365 days", "٣٦٥ يوماً"),
  ];
  function table(rows: Plan[]) {
    return (
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>{t("Pick", "اختيار")}</th>
              {cols.map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((p) => (
              <tr
                key={p.brand + p.name + p.days + p.detail}
                className={cart.includes(p) ? "selected" : ""}
              >
                <td>
                  <button
                    disabled={!cart.includes(p) && cart.length === 4}
                    aria-label={p.name}
                    aria-pressed={cart.includes(p)}
                    onClick={() =>
                      C(
                        cart.includes(p)
                          ? cart.filter((x) => x !== p)
                          : [...cart, p],
                      )
                    }
                  >
                    {cart.includes(p) ? <Check size={15} /> : "+"}
                  </button>
                </td>
                <td>
                  <a href={p.url}>
                    {p.brand} · {p.name} ↗
                  </a>
                  <br />
                  <small>{t(p.detail, localTerms(p.detail))}</small>
                  {published.includes(p) &&
                    evidence[published.indexOf(p)].method !== "Missing" &&
                    !feed?.extracted.has(published.indexOf(p)) && (
                      <small style={{ display: "block" }}>
                        <a href={evidence[published.indexOf(p)].source}>
                          {evidence[published.indexOf(p)].method === "Manual"
                            ? t("Manual review", "مراجعة يدوية")
                            : t("Archived extraction", "استخراج مؤرشف")}{" "}
                          · 2027-01-01 ↗
                        </a>
                      </small>
                    )}
                  {feed &&
                    published.includes(p) &&
                    !p.detail.includes(" · Web ") &&
                    !p.detail.includes(" · PDF ") && (
                      <small style={{ display: "block" }}>
                        {feed.sources.some(
                          ([u, v]) =>
                            u === p.url.split("#")[0] &&
                            v === "matched" &&
                            u.endsWith(".pdf"),
                        )
                          ? t(
                              "Snapshot · PDF unchanged",
                              "سعر محفوظ · ملف PDF لم يتغير",
                            )
                          : t(
                              "Snapshot · price unverified",
                              "سعر محفوظ · غير متحقق منه",
                            )}
                      </small>
                    )}
                </td>
                <td>{p.price}</td>
                <td>{p.gb}</td>
                <td>{p.minutes < 0 ? "∞" : p.minutes}</td>
                <td>
                  {p.days ? p.days + t(" days", " يوم") : t("Monthly", "شهري")}
                </td>
                <td>{num(p.price / p.gb)}</td>
                <td>{p.visitor ? "—" : num(p.annual)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  return (
    <>
      <section>
        <div className="row">
          <h3>{t("Find a package", "اختر باقة")}</h3>
          <Country
            code={code}
            onChange={(c) => {
              pick(c);
              B(0);
              G(0);
              M(0);
              F("");
              K("all");
              C([]);
              V(false);
            }}
          />
          <select
            value={kind}
            aria-label={t("Package type", "نوع الباقة")}
            onChange={(e) => K(e.target.value)}
          >
            <option value="all">{t("All packages", "كل الباقات")}</option>
            <option value="voice">
              {t("Prepaid voice", "صوت مسبق الدفع")}
            </option>
            <option value="post">{t("Postpaid", "مفوتر")}</option>
            <option value="data">
              {t("Data & add-ons", "بيانات وإضافات")}
            </option>
          </select>
          <select
            aria-label={t("Provider", "المشغل")}
            value={brand}
            onChange={(e) => F(e.target.value)}
          >
            <option value="">{t("All providers", "كل الشركات")}</option>
            {Array.from(
              new Set(
                catalogue.filter((p) => p.c === code).map((p) => p.brand),
              ),
            ).map((a) => (
              <option key={a}>{a}</option>
            ))}
          </select>
        </div>
        <div className="grid filters">
          <Field
            title={t("Budget per cycle", "ميزانية الدورة") + " · " + unit}
            value={b}
            set={B}
            step={0.01}
          />
          <Field
            title={t("Minimum GB", "الحد الأدنى للبيانات")}
            value={g}
            set={G}
            step={0.05}
          />
          <Field
            title={t("Minimum minutes", "الحد الأدنى للدقائق")}
            value={m}
            set={M}
          />
          <Field
            title={t("Minimum days", "الحد الأدنى للأيام")}
            value={d}
            set={D}
            max={365}
          />
        </div>
        <div className="toolbar">
          <select
            aria-label={t("Sort", "ترتيب")}
            value={sort}
            onChange={(e) => S(e.target.value)}
          >
            <option value="price">
              {t("Lowest cycle price", "أقل سعر للدورة")}
            </option>
            <option value="unit">
              {t("Lowest per GB", "أقل سعر للغيغابايت")}
            </option>
            <option value="annual">
              {t("Lowest annual scenario", "أقل تكلفة سنوية تقديرية")}
            </option>
          </select>
          {code === "ARE" && (
            <label>
              <input
                type="checkbox"
                checked={visitor}
                onChange={(e) => V(e.target.checked)}
              />
              {t("Include visitor SIMs", "إظهار باقات الزائر")}
            </label>
          )}
        </div>
        <small>
          {t(
            "Zero removes a filter. Amounts are per cycle. Base data excludes app-only bonuses. Voice allowances may include flex minutes. Check taxes, add-on eligibility, renewal and fair use at the linked source.",
            "صفر يلغي الفلتر. البيانات الأساسية تستبعد مكافآت التطبيقات. قد تشمل الدقائق مكالمات مرنة. تحقق من الضرائب والأهلية والتجديد والاستخدام العادل في المصدر.",
          )}
        </small>
      </section>

      <section>
        <div className="toolbar">
          <button
            onClick={() =>
              download("gulfsignal-evidence.csv", evidenceCsv(feed))
            }
          >
            {t("Download price evidence", "تنزيل أدلة الأسعار")} ↓
          </button>
          <button disabled={checking} onClick={refresh}>
            {checking
              ? t("Checking…", "جارٍ الفحص…")
              : t("Load daily price check", "تحميل فحص الأسعار اليومي")}
          </button>
          {feed && (
            <button
              onClick={() => {
                replace(undefined);
                C([]);
              }}
            >
              {t("Restore snapshot", "استعادة النسخة")}
            </button>
          )}
        </div>
        <p>
          {t(
            "Loads the latest public report from GitHub and clears your shortlist. Only matching offers update. Other prices stay at their published values.",
            "يحمّل آخر تقرير عام من غيت هب ويمسح المفضلة. تتحدث العروض المتطابقة فقط وتبقى الأسعار الأخرى كما نُشرت.",
          )}
        </p>
        <details>
          <summary>
            {t("Source review", "مراجعة المصادر")} · {machine + manual}/
            {plans.length} · 2027-01-01
          </summary>
          <p>
            {t(
              "Dubai review date. Published terms can change. The daily check runs separately and covers a subset. Your local quotes are excluded from this export.",
              "تاريخ المراجعة بتوقيت دبي. قد تتغير الشروط المنشورة. يشمل الفحص اليومي مجموعة فرعية. لا يشمل التصدير العروض المحلية.",
            )}
          </p>
          <div className="toolbar">
            <a href={archiveURL}>
              {machine} {t("archived extractions", "نتيجة مؤرشفة")} ↗
            </a>
            <span>
              {manual} {t("manual readings", "مراجعة يدوية")}
            </span>
          </div>
        </details>
        {failed && (
          <p role="alert">
            {t(
              "Report missing, stale or incompatible. Showing snapshot prices.",
              "التقرير غير متوفر أو قديم أو غير متوافق. نعرض الأسعار المحفوظة.",
            )}
          </p>
        )}
        {feed && (
          <div className="toolbar">
            <label>
              <input
                type="checkbox"
                checked={onlyExtracted}
                onChange={(e) => {
                  limit(e.target.checked);
                  F("");
                }}
              />
              {t("Extracted offers only", "العروض المستخرجة فقط")}
            </label>
            {breakdown.map((r) => (
              <small key={r.c}>
                {r.c} {r.parsed}/{r.all}
              </small>
            ))}
          </div>
        )}
        {feed && (
          <details>
            <summary>
              {feed.count} {t("prices parsed", "أسعار مستخرجة")} ·{" "}
              {feed.checked.slice(0, 16).replace("T", " ")} UTC
            </summary>
            <p>
              {t(
                "A matching page signature does not confirm the price. Changed or unreadable pages need review. Web and PDF mark extracted prices by source. The date is the check date.",
                "تطابق بصمة الصفحة لا يثبت السعر. تتطلب الصفحات المتغيرة أو غير المقروءة مراجعة. تشير Web وPDF إلى مصدر السعر المستخرج وتاريخ الفحص.",
              )}
            </p>
            {feed.sources.map(([url, status], i) => (
              <p key={url}>
                <a href={url}>
                  {i + 1} · {new URL(url).hostname} ↗
                </a>{" "}
                · {status}
              </p>
            ))}
          </details>
        )}
        <details key={code}>
          <summary>
            {t("Compare a current provider quote", "مقارنة عرض حالي من المشغل")}
          </summary>
          <p>
            {t(
              "Enter a regular offer from the provider. Local quotes are unverified and disappear when leaving this page. Use 0 days for monthly billing and −1 for unlimited minutes.",
              "أدخل عرضاً عادياً من المشغل. العروض المحلية غير موثقة وتختفي عند مغادرة الصفحة. أدخل ٠ يوم للفوترة الشهرية و−١ للدقائق المفتوحة.",
            )}
          </p>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const data = new FormData(e.currentTarget);
              const [brand, domain] =
                networks[code][Number(data.get("network"))];
              const days = Number(data.get("days")),
                price = Number(data.get("price"));
              const quote: Plan = {
                c: code,
                brand,
                name: String(data.get("title")).trim(),
                url: "https://" + domain,
                gb: Number(data.get("gb")),
                price,
                minutes: Number(data.get("minutes")),
                days,
                annual: price * (days ? Math.ceil(365 / days) : 12),
                visitor: false,
                detail:
                  (data.has("post") ? "Postpaid · " : "") +
                  "Local quote #" +
                  (quotes.length + 1) +
                  " · " +
                  new Date().toISOString().slice(0, 10),
              };
              update([quote, ...quotes]);
              limit(false);
              B(0);
              G(0);
              M(0);
              D(0);
              K("all");
              F(brand);
              S("price");
              e.currentTarget.reset();
            }}
          >
            <div className="grid fields">
              <label>
                {t("Quote provider", "مشغل العرض")}
                <select name="network">
                  {networks[code].map(([name], i) => (
                    <option key={name} value={i}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                {t("Offer name", "اسم العرض")}
                <input name="title" required pattern=".*\S.*" maxLength={50} />
              </label>
              <label>
                {unit}
                <input
                  name="price"
                  type="number"
                  min=".001"
                  max="100000"
                  step=".001"
                  required
                />
              </label>
              <label>
                GB
                <input
                  name="gb"
                  type="number"
                  min=".001"
                  max="100000"
                  step=".001"
                  required
                />
              </label>
              <label>
                {t("Minutes", "الدقائق")}
                <input
                  name="minutes"
                  type="number"
                  min="-1"
                  max="1000000"
                  required
                />
              </label>
              <label>
                {t("Days", "الأيام")}
                <input name="days" type="number" min="0" max="365" required />
              </label>
            </div>
            <div className="toolbar">
              <label>
                <input name="post" type="checkbox" />
                {t("Postpaid", "مفوتر")}
              </label>
              <button>{t("Add quote", "إضافة العرض")}</button>
              {quotes.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    update([]);
                    C(cart.filter((x) => published.includes(x)));
                    F("");
                  }}
                >
                  {t("Clear all local quotes", "مسح كل العروض المحلية")} (
                  {quotes.length})
                </button>
              )}
            </div>
          </form>
        </details>
      </section>
      {cart.length > 0 && (
        <section>
          <div className="row">
            <h3>
              {t("Shortlist", "المفضلة")} · {cart.length}/4
            </h3>
            <button onClick={() => C([])}>{t("Clear", "مسح")}</button>
          </div>
          {table(cart)}
        </section>
      )}
      <section>
        <h3>
          {list.length} {t("matches", "نتيجة")} · {plans.length}{" "}
          {t("published offers across six markets", "عرض في ستة أسواق")}
        </h3>
        {list.length ? (
          table(list)
        ) : (
          <p>
            {t(
              "No match. Try reducing the minimum days or increasing your budget.",
              "لا توجد نتائج. قلل المدة أو زد الميزانية.",
            )}
          </p>
        )}
        <p>
          {t(
            "31 Dec 2026 – 1 Jan 2027 snapshot. Annual scenario buys whole cycles to cover 365 days at the quoted price, or 12 monthly charges. A month counts as 30 days only for filtering. Excludes activation, base-plan cost for add-ons and any tax not already included. Availability can change.",
            "لقطة ٣١ ديسمبر ٢٠٢٦ إلى ١ يناير ٢٠٢٧. التكلفة التقديرية لدورات كاملة تغطي سنة أو ١٢ دفعة شهرية. الشهر ٣٠ يوماً للتصفية. تستثنى رسوم التفعيل والباقة الأساسية للإضافات والضرائب غير المدرجة.",
          )}
        </p>
      </section>
    </>
  );
}
