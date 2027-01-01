import { useState } from "react";
import { Metric, Field, useT, pct, num, download } from "./common";
import { value, survival, allocate, feedback, drift } from "../lib/analytics";
import study from "../lib/experiments.json";

const demo = "1,8,0\n2,6,1\n3,7,2\n4,4,0\n5,4,1\n6,5,62";
export function Lifetime() {
  const t = useT(),
    [rate, R] = useState(3),
    [margin, M] = useState(140),
    [disc, D] = useState(9),
    [months, H] = useState(36),
    [cost, C] = useState(400),
    [text, set] = useState(demo);
  const curve = value(rate, months, margin, disc, cost);
  const last = curve.at(-1)!,
    breakeven = curve.find((a) => a.net >= 0);
  let rows: ReturnType<typeof survival> = [];
  try {
    rows = survival(
      text
        .trim()
        .split(/\r?\n/)
        .map((s) => {
          if (!/^\s*\d+\s*,\s*\d+\s*,\s*\d+\s*$/.test(s)) throw Error();
          const [month, events, censored] = s.split(",").map(Number);
          return { month, events, censored };
        }),
    );
  } catch {}
  return (
    <>
      <p className="notice">
        {t(
          "Scenario model in AED. Choose a monthly cancellation probability independently of the sample churn score. Contributions arrive at month-end only for active accounts.",
          "محاكاة بالدرهم. اختر احتمال المغادرة الشهري بشكل مستقل عن درجة النموذج. المساهمة في نهاية الشهر للحسابات النشطة فقط.",
        )}
      </p>
      <div className="grid three">
        <Metric
          title={t("Net customer value", "صافي قيمة العميل")}
          value={"AED " + num(last.net)}
          note={months + t(" months", " شهراً")}
        />
        <Metric
          title={t("Payback month", "شهر التعادل")}
          value={breakeven ? String(breakeven.month) : "—"}
        />
        <Metric
          title={t("Remaining active", "نسبة البقاء")}
          value={pct(last.active)}
        />
      </div>
      <section>
        <h3>{t("Discounted contribution", "المساهمة المخصومة")}</h3>
        <div className="grid filters">
          <Field
            title={t("Monthly churn %", "المغادرة الشهرية ٪")}
            value={rate}
            set={R}
            max={100}
            step={0.1}
          />
          <Field
            title={t("Monthly margin", "الهامش الشهري")}
            value={margin}
            set={M}
          />
          <Field
            title={t("Annual discount %", "الخصم السنوي ٪")}
            value={disc}
            set={D}
            max={100}
            step={0.1}
          />
          <Field
            title={t("Months", "عدد الأشهر")}
            value={months}
            set={H}
            min={1}
            max={120}
          />
          <Field
            title={t("Acquisition cost", "تكلفة الاستحواذ")}
            value={cost}
            set={C}
          />
        </div>
        <div className="strip" dir="ltr">
          {curve.map((r) => (
            <i
              key={r.month}
              title={r.month + " · " + pct(r.active) + " · AED " + num(r.net)}
              style={{
                height: pct(r.active),
                background: r.net < 0 ? "#a5b3c8" : "#107e76",
              }}
            />
          ))}
        </div>
        <p>
          {t(
            "Active share by month. Green begins at payback. Hover for monthly values.",
            "نسبة الحسابات النشطة شهرياً. الأخضر يبدأ عند التعادل.",
          )}
        </p>
        <button
          onClick={() =>
            download(
              "value.csv",
              [
                "month,active,netAED",
                ...curve.map((r) => [r.month, r.active, r.net].join(",")),
              ].join("\n"),
            )
          }
        >
          {t("Export curve", "تصدير المنحنى")} ↓
        </button>
      </section>
      <section>
        <h3>
          {t("Cohort survival · Kaplan–Meier", "تحليل البقاء · كابلان ماير")}
        </h3>
        <p>
          {t(
            "Synthetic example. Replace with one complete cohort. Each line is month, cancellations, censored accounts (last observed active). Include remaining active accounts at study end. Assumes everyone starts together and censoring is independent. Events precede censoring within each month.",
            "مثال اصطناعي. أدخل لكل سطر الشهر وعدد المغادرين وعدد من انتهت متابعتهم وهم نشطون. أدرج الحسابات المتبقية في النهاية. يفترض بداية موحدة ورقابة مستقلة. تُحسب المغادرات أولاً.",
          )}
        </p>
        <div className="grid two">
          <div>
            <textarea
              dir="ltr"
              rows={8}
              maxLength={30000}
              aria-label={t("Cohort", "المجموعة")}
              value={text}
              onChange={(e) => set(e.target.value)}
            />
            <button onClick={() => set(demo)}>
              {t("Restore example", "استعادة المثال")}
            </button>
          </div>
          {!rows.length ? (
            <p role="alert">
              {t(
                "Use increasing months, non-negative integer counts and at least one account.",
                "أدخل أشهراً تصاعدية وأعداداً صحيحة غير سالبة.",
              )}
            </p>
          ) : (
            <div className="scroll limited">
              <table>
                <thead>
                  <tr>
                    <th>{t("Month", "الشهر")}</th>
                    <th>{t("At risk", "تحت المتابعة")}</th>
                    <th>{t("Survival", "البقاء")}</th>
                    <th>≈95%</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.month}>
                      <td>{r.month}</td>
                      <td>{r.n}</td>
                      <td>{pct(r.s)}</td>
                      <td>
                        {r.s === 0 || r.s === 1
                          ? "—"
                          : pct(r.lo) + " – " + pct(r.hi)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
        <small>
          {t(
            "Approximate Greenwood normal intervals. Small cohorts can produce unreliable bounds.",
            "فواصل تقريبية بطريقة غرينوود. النتائج أقل ثقة للعينات الصغيرة.",
          )}
        </small>
      </section>
    </>
  );
}
export function Optimize() {
  const t = useT(),
    [budget, B] = useState(15000),
    [offers, set] = useState([
      { cap: 600, cost: 10, margin: 250, lift: 7 },
      { cap: 250, cost: 35, margin: 520, lift: 13 },
      { cap: 400, cost: 22, margin: 300, lift: 5 },
    ]);
  const res = allocate(offers, budget);
  return (
    <section>
      <h3>{t("Allocate a shared budget", "توزيع ميزانية مشتركة")}</h3>
      <p>
        {t(
          "Independent scenario. Each offer has its own non-overlapping audience. An integer optimizer maximizes incremental profit, can leave cash unspent and skips loss-making offers. Inputs are assumptions in AED, with uplift in percentage points.",
          "سيناريو مستقل لجماهير غير متداخلة. يختار المحسن أعداداً صحيحة لتعظيم الربح ويستبعد العروض الخاسرة. التكاليف بالدرهم والأثر بالنقاط المئوية.",
        )}
      </p>
      <Field
        title={t("Shared budget · AED", "الميزانية بالدرهم")}
        value={budget}
        set={B}
        max={200000}
      />
      {offers.map((o, i) => (
        <div className="allocation" key={i}>
          <strong>
            {
              [
                t("Support", "دعم"),
                t("Discount", "خصم"),
                t("Data boost", "بيانات"),
              ][i]
            }
          </strong>
          {(["cap", "cost", "margin", "lift"] as const).map((k, j) => (
            <Field
              key={k}
              title={
                [
                  t("Audience", "الجمهور"),
                  t("Cost", "التكلفة"),
                  t("Margin", "الهامش"),
                  t("Lift · pp", "الزيادة"),
                ][j]
              }
              value={o[k]}
              set={(v) =>
                set(offers.map((r, a) => (i === a ? { ...r, [k]: v } : r)))
              }
              min={k === "cost" ? 1 : 0}
              max={k === "lift" ? 100 : 100000}
              step={k === "lift" ? 0.1 : 1}
            />
          ))}
          <strong className="positive">
            {res.counts[i]} / {o.cap}
          </strong>
        </div>
      ))}
      <div className="grid three">
        <Metric
          title={t("Spend", "الإنفاق")}
          value={num(res.spend)}
          note={"AED"}
        />
        <Metric
          title={t("Additional saves", "الاستبقاء الإضافي")}
          value={num(res.saves)}
        />
        <Metric
          title={t("Net gain", "صافي الربح")}
          value={"AED " + num(res.gain)}
        />
      </div>
    </section>
  );
}
const sample =
  "Great network and fast internet\nالدعم ممتاز\nSlow connection and expensive plan\nالفاتورة غالية\nRoaming is not good\nشكرا خدمة رائعة";
export function Voice() {
  const t = useT(),
    [raw, edit] = useState(sample);
  const lines = raw
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 500)
    .map((s) => ({ text: s, ...feedback(s) }));
  const names = [
    t("Network", "الشبكة"),
    t("Price", "الأسعار"),
    t("Billing", "الفواتير"),
    t("Service", "الخدمة"),
    t("Roaming", "التجوال"),
    t("Cancellation", "المغادرة"),
  ];
  const labels = [
    t("Negative", "سلبي"),
    t("Mixed or unknown", "مختلط أو مجهول"),
    t("Positive", "إيجابي"),
  ];
  return (
    <>
      <p className="notice">
        {t(
          "Local English and Arabic keyword analysis. Sample comments are invented. Use feedback you have permission to analyze, without personal details. Rules can miss dialect, irony and context. Results cannot rank operators.",
          "تحليل محلي لكلمات عربية وإنجليزية. الأمثلة اصطناعية. استخدم نصوصاً مسموحاً بها بلا بيانات شخصية. قد لا تُفهم اللهجات والسخرية. النتائج لا ترتب المشغلين.",
        )}
      </p>
      <div className="grid two">
        <section>
          <h3>{t("One comment per line", "تعليق في كل سطر")}</h3>
          <textarea
            rows={8}
            dir="auto"
            maxLength={30000}
            aria-label={t("Feedback", "التعليقات")}
            value={raw}
            onChange={(e) => edit(e.target.value)}
          />
          <div className="row">
            <button onClick={() => edit("")}>{t("Clear", "مسح")}</button>
            <button onClick={() => edit(sample)}>
              {t("Examples", "أمثلة")}
            </button>
            <small>
              {t("First 500 · analyzed", "أول ٥٠٠ · تم تحليل")} {lines.length}
            </small>
          </div>
        </section>
        <section>
          <h3>{t("Topic mentions", "الموضوعات")}</h3>
          {names.map((name, i) => {
            const n = lines.filter((x) => x.topics.includes(i)).length;
            return (
              <div key={i} className="barrow">
                <span>{name}</span>
                <i>
                  <b style={{ width: pct(n / (lines.length || 1)) }} />
                </i>
                {n}
              </div>
            );
          })}
        </section>
      </div>
      <div className="grid three">
        {labels.map((v, i) => (
          <Metric
            key={i}
            title={v}
            value={String(lines.filter((x) => x.label === i - 1).length)}
          />
        ))}
      </div>
      <section>
        <h3>{t("Review classifications", "مراجعة التصنيفات")}</h3>
        <p>
          {t(
            "Matching words vote equally. A negation in the previous two words reverses that vote.",
            "لكل كلمة مطابقة وزن متساو. النفي في الكلمتين السابقتين يعكس الاتجاه.",
          )}
        </p>
        {lines.map((r, i) => (
          <div key={i} className="entry">
            <span dir="auto" className="comment">
              {r.text}
            </span>
            <small>{r.matches.join(" · ")}</small>
            <b
              className={
                r.label === 1 ? "positive" : r.label === -1 ? "negative" : ""
              }
            >
              {labels[r.label + 1]}
            </b>
          </div>
        ))}
      </section>
    </>
  );
}
export function Monitor({ values }: { values: number[] }) {
  const t = useT(),
    { bins, psi, js } = drift(values);
  return (
    <details open={values.length >= 200}>
      <summary>
        {t("Batch score drift", "انحراف درجات الملف")} ·{" "}
        {values.length < 200
          ? t("Small sample", "عينة صغيرة")
          : "PSI " + psi.toFixed(3) + " · JS " + js.toFixed(3) + " bits"}
      </summary>
      <p>
        {t(
          "Population stability index compares ten score bins with the training sample, adding half a count to each bin. Review distribution changes separately from accuracy. No outcomes are inferred.",
          "يقارن مؤشر الاستقرار عشر فئات بتوزيع التدريب مع إضافة نصف مشاهدة لكل فئة. تغير التوزيع لا يقيس الدقة.",
        )}
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>{t("Score", "الدرجة")}</th>
              <th>{t("Training", "التدريب")}</th>
              <th>{t("Batch", "الملف")}</th>
            </tr>
          </thead>
          <tbody>
            {bins.map((b, i) => (
              <tr key={i}>
                <td>
                  {i * 10}–{i * 10 + 10}%
                </td>
                <td>{pct(b.reference)}</td>
                <td>{pct(b.batch)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
export function Tuning() {
  const t = useT(),
    x = study;
  return (
    <section>
      <h3>
        {t(
          "Model selection and operating cost",
          "اختيار النموذج وتكلفة القرار",
        )}
      </h3>
      <p>
        {t(
          "12 boosting settings × four stratified training folds. The best mean average precision selected the candidate. Sigmoid calibration used validation data. The test split was reused for research.",
          "١٢ إعداداً وأربع طيات طبقية للتدريب. اختير النموذج حسب متوسط الدقة وعُيّر على بيانات التحقق. استُخدمت عينة الاختبار سابقاً.",
        )}
      </p>
      <div className="grid three">
        <Metric
          title="ROC-AUC"
          value={x.raw.auc.toFixed(3)}
          note={t("Tuned boosting", "التعزيز المضبوط")}
        />
        <Metric
          title={t("Brier before → after", "قبل المعايرة وبعدها")}
          value={x.calibrated.brier.toFixed(5)}
          note={t("Before", "قبل") + " " + x.raw.brier.toFixed(5)}
        />
        <Metric
          title={t("Logistic threshold", "عتبة الانحدار")}
          value={pct(x.threshold)}
          note={t("Validation cost ratio 3:1", "نسبة التكلفة ٣ إلى ١")}
        />
      </div>
      <p>
        {t(
          "If a miss costs three false alarms, validation selects 35%. On the test set this catches 271 of 374 churners and produces 221 false alarms. At 50% it catches 205 with 118 false alarms. The assumed costs are illustrative.",
          "إذا كانت تكلفة تفويت حالة ثلاثة أضعاف الإنذار الخاطئ فالعتبة المختارة ٣٥٪. تكشف ٢٧١ من ٣٧٤ وتنتج ٢٢١ إنذاراً خاطئاً. عند ٥٠٪ تكشف ٢٠٥ مع ١١٨ إنذاراً. التكاليف افتراضية.",
        )}
      </p>
      <details>
        <summary>{t("Training leaderboard", "نتائج التدريب")}</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {["Leaves", "Iterations", "L2", "AP", "SD"].map((v) => (
                  <th key={v}>{v}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {x.trials.map((v, i) => (
                <tr key={i}>
                  <td>{v.max_leaf_nodes}</td>
                  <td>{v.max_iter}</td>
                  <td>{v.l2_regularization}</td>
                  <td>{v.ap.toFixed(4)}</td>
                  <td>{v.sd.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <details>
        <summary>
          {t(
            "Churn captured by contact capacity · logistic regression",
            "المغادرون المكتشفون حسب سعة التواصل",
          )}
        </summary>
        {x.gain.map((v) => (
          <div key={v.reach} className="barrow">
            <span>
              {pct(v.reach)} {t("contacted", "تواصل")}
            </span>
            <i>
              <b style={{ width: pct(v.capture) }} />
            </i>
            {pct(v.capture)}
          </div>
        ))}
      </details>
    </section>
  );
}
