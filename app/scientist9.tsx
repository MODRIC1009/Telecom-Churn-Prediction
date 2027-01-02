import { active10, record10 } from "../lib/case10";
import { useState, useEffect } from "react";
import { Atom, Download } from "lucide-react";
import study from "../lib/scientist9.json";
import { download, useT, num, pct } from "./common";
import { Stats, Slider } from "./five";

const fmt = (v: number) => v.toFixed(4);
const interval = (a: number, b: number) => "[" + fmt(a) + ", " + fmt(b) + "]";
function Table9({
  heads,
  rows,
}: {
  heads: string[];
  rows: (string | number)[][];
}) {
  return (
    <div className="scroll9" tabIndex={0}>
      <table>
        <thead>
          <tr>
            {heads.map((k, i) => (
              <th key={i}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) => (
                <td key={j}>
                  <bdi>{v}</bdi>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function Trace9({
  a,
  b,
  legend,
}: {
  a: number[];
  b: number[];
  legend: string;
}) {
  const lo = Math.min(...a, ...b),
    hi = Math.max(...a, ...b);
  return (
    <figure className="trace9">
      <svg viewBox="0 0 600 164" aria-label={legend} role="img">
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path
              d={"M64 " + (12 + v * 134) + "H587"}
              stroke="currentColor"
              opacity=".15"
            />
            <text
              x="30"
              y={17 + v * 134}
              fontSize="13"
              textAnchor="middle"
              fill="currentColor"
            >
              {(hi - v * (hi - lo)).toFixed(3)}
            </text>
          </g>
        ))}
        {[a, b].map((x, i) => (
          <polyline
            key={i}
            fill="none"
            stroke={i ? "#ee8445" : "#2089e6"}
            strokeWidth={3}
            strokeLinejoin="round"
            points={x
              .map(
                (n, j) =>
                  64 +
                  (523 * j) / (x.length - 1) +
                  "," +
                  (12 + (134 * (hi - n)) / (hi - lo || 1)),
              )
              .join(" ")}
          />
        ))}
      </svg>
      <figcaption>{legend}</figcaption>
    </figure>
  );
}
export default function Scientist() {
  const t = useT(),
    [tab, open] = useState(active10()?.scientist.tab ?? 0),
    [idx, select] = useState(active10()?.scientist.idx ?? 2),
    [cut, threshold] = useState(active10()?.scientist.cut ?? 50),
    [cost, price] = useState(active10()?.scientist.cost ?? 4),
    [contactCost, setContactCost] = useState(
      active10()?.scientist.contactCost ?? 1,
    ),
    [drop, choose] = useState(active10()?.scientist.drop ?? 2),
    [nominal, level] = useState(active10()?.scientist.nominal ?? 0.8),
    [run, trial] = useState(
      active10()?.scientist.run ??
        study.trials.findIndex(
          (x) =>
            x.mode === study.selected.mode && x.power === study.selected.power,
        ),
    );
  useEffect(
    () =>
      record10("scientist", {
        tab,
        idx,
        cut,
        cost,
        contactCost,
        drop,
        nominal,
        run,
      }),
    [tab, idx, cut, cost, contactCost, drop, nominal, run],
  );
  const tabs = [
    t("Models", "النماذج"),
    t("Feature search", "بحث السمات"),
    t("Resilience", "المتانة"),
    t("Forecasts", "التوقعات"),
    t("Randomized trial", "تجربة عشوائية"),
    t("Reproduce", "إعادة التجربة"),
  ];
  const m = study.models[idx],
    pair = study.pairs.find((p) => p.name === m.name),
    matrix = m.thresholds.find((x) => x.cut === cut)!;
  const baseline = study.models[0],
    f = study.federated.fits[drop],
    steps = study.stream.steps,
    chosen = study.trials[run],
    forecast = study.rolling.filter((x) => x.nominal === nominal);
  const coverage =
    forecast.reduce((n, x) => n + x.covered, 0) /
    forecast.reduce((n, x) => n + x.n, 0);
  const names = [
    t("Logistic", "لوجستي"),
    t("Boosted trees", "أشجار معززة"),
    t("Tuned logistic", "لوجستي محسّن"),
    t("Synthetic prior", "تدريب اصطناعي"),
    t("Shuffled labels", "تسميات عشوائية"),
  ];
  const modes: Record<string, string> = {
    base: t("Original", "الأصل"),
    both: t("Logs + interactions", "لوغاريتمات وتفاعلات"),
    log: t("Logs", "لوغاريتمات"),
    cross: t("Interactions", "تفاعلات"),
    noTenure: t("Omit tenure", "حذف المدة"),
    noContract: t("Omit contract", "حذف العقد"),
  };
  const effect = study.causal.policies[2];
  const brief = [
    t(
      "IBM sample · 1,409 held-out rows. Exploratory research only.",
      "عينة IBM · ١٤٠٩ صفوف للاختبار. بحث استكشافي فقط.",
    ),
    names[idx] +
      " · AUC " +
      fmt(m.auc) +
      " · Brier " +
      fmt(m.brier) +
      " · ECE " +
      fmt(m.ece),
    pair
      ? t("Brier difference vs logistic", "فرق بريير عن اللوجستي") +
        " " +
        fmt(pair.delta) +
        " · 95% " +
        interval(pair.lo, pair.hi) +
        " · Holm p " +
        fmt(pair.holm)
      : t("Reference model", "النموذج المرجعي"),
    t("At the selected threshold", "عند العتبة المحددة") +
      " " +
      cut +
      "% · FP " +
      matrix.fp +
      " · FN " +
      matrix.fn +
      " · " +
      t("weighted errors", "الأخطاء المرجحة") +
      " " +
      (matrix.fp + cost * matrix.fn) +
      " (FN × " +
      cost +
      ")",
    t(
      "Synthetic training changed correlations by up to",
      "أقصى تغير للارتباط بعد التدريب الاصطناعي",
    ) +
      " " +
      fmt(study.synthetic.corrGap),
    t("Rolling coverage", "التغطية المتتابعة") +
      " " +
      pct(coverage) +
      " / " +
      pct(nominal),
    t(
      "Orange rule · estimated churn reduction",
      "قاعدة أورانج · الانخفاض المقدر للتسرب",
    ) +
      " " +
      fmt(effect.gain) +
      " · 95% " +
      interval(effect.lo, effect.hi),
    effect.lo <= 0 && effect.hi >= 0
      ? t(
          "The interval includes zero. No carrier-level claim or automatic promotion.",
          "يشمل النطاق الصفر. لا استنتاجات للمشغلين أو ترقية تلقائية.",
        )
      : t(
          "The interval excludes zero in this sample only.",
          "النطاق يستبعد الصفر في هذه العينة فقط.",
        ),
    t(
      "Rule value per 1,000 eligible accounts",
      "قيمة القاعدة لكل ألف حساب مؤهل",
    ) +
      " · " +
      num(1000 * (100 * effect.gain - contactCost * effect.share)) +
      " · " +
      t("contact cost", "تكلفة الاتصال") +
      " " +
      contactCost +
      " · " +
      t("retention value", "قيمة الاحتفاظ") +
      " 100",
    t("Final round under dropout", "الجولة الأخيرة مع الغياب") +
      " " +
      pct(f.dropout) +
      " · Brier " +
      fmt(f.rounds[23].brier),
    t("Selected training recipe", "إعدادات التدريب المختارة") +
      " · " +
      modes[study.selected.mode] +
      " · C " +
      10 ** study.selected.power,
    ...study.pairs.map(
      (p, i) =>
        names[i + 1] +
        " · Δ Brier " +
        fmt(p.delta) +
        " · Holm p " +
        fmt(p.holm),
    ),
  ];
  function export9(json: boolean) {
    const content = json
      ? JSON.stringify(
          {
            study,
            view: {
              model: m.name,
              cut,
              falseNegativeCost: cost,
              contactCost,
              dropout: f.dropout,
              nominal,
              trial: run + 1,
            },
            brief,
          },
          null,
          2,
        )
      : [
          "# GulfSignal 9.0 · " + names[idx],
          ...brief,
          "## " + t("Study record", "سجل الدراسة"),
          "SHA-256 " + study.recipe,
          "python -m backend.scientist9 --verify",
        ].join("\n\n");
    download(
      json ? "Scientist-9.json" : "Scientist-9.md",
      new Blob([content], {
        type: json ? "application/json" : "text/markdown;charset=utf-8",
      }),
    );
  }
  return (
    <div className="science9">
      <div className="banner9">
        <div>
          <small>
            <Atom size={18} /> GULFSIGNAL / SCIENTIST &nbsp; · &nbsp; 09
          </small>
          <h2>{t("How reliable is the result?", "ما مدى موثوقية النتيجة؟")}</h2>
          <p>
            {t(
              "Explore a saved CPU study. Change assumptions locally. Training runs separately and never replaces the deployed model.",
              "استكشف تجربة محفوظة وغيّر الافتراضات محلياً. التدريب منفصل ولا يستبدل النموذج المستخدم.",
            )}
          </p>
        </div>
        <div className="actions9">
          <button onClick={() => export9(false)}>
            <Download size={15} />
            {t("Research brief", "ملخص البحث")}
          </button>
          <button onClick={() => export9(true)}>JSON</button>
        </div>
      </div>
      <div className="actions9">
        {tabs.map((x, i) => (
          <button key={i} aria-pressed={i === tab} onClick={() => open(i)}>
            {x}
          </button>
        ))}
      </div>
      {tab === 0 && (
        <>
          <div className="grid9">
            <section className="card">
              <h3>{t("Held-out performance", "أداء الاختبار")} · IBM</h3>
              <small>
                {t(
                  "Choose a model. Shorter bars mean lower Brier loss.",
                  "اختر نموذجاً. الشريط الأقصر يعني خسارة بريير أقل.",
                )}
              </small>
              {study.models.map((x, i) => (
                <button
                  key={i}
                  className="rank9"
                  aria-pressed={i === idx}
                  onClick={() => select(i)}
                >
                  <span>{names[i]}</span>
                  <i>
                    <b style={{ width: pct(x.brier / 0.21) }} />
                  </i>
                  <strong>{fmt(x.brier)}</strong>
                </button>
              ))}
              <p>
                {t(
                  "4,225 training · 1,409 validation · 1,409 test. The split has been examined in earlier releases. These comparisons are exploratory.",
                  "٤٢٢٥ للتدريب و١٤٠٩ للتحقق و١٤٠٩ للاختبار. سبق فحص العينة في إصدارات سابقة. المقارنات استكشافية.",
                )}
              </p>
            </section>
            <section className="card">
              <h3>
                {names[idx]} · {t("Calibration", "المعايرة")}
              </h3>
              <Trace9
                a={m.bins.map((b) => b.predicted)}
                b={m.bins.map((b) => b.actual)}
                legend={t(
                  "Blue predicted · orange observed · ten risk groups",
                  "الأزرق متوقع · البرتقالي مرصود · عشر مجموعات",
                )}
              />
              <p>{brief[2]}</p>
              <p>
                {idx === 4
                  ? t(
                      "Negative control. Training labels were permuted before fitting.",
                      "ضابط سلبي. تم تبديل التسميات قبل التدريب.",
                    )
                  : idx === 3
                    ? t(
                        "80 synthetic tasks trained a neighbourhood classifier. IBM training neighbours are required for inference.",
                        "تم تدريب مصنف الجوار على ٨٠ مهمة اصطناعية. يتطلب التنبؤ جيران عينة التدريب.",
                      )
                    : t(
                        "Paired resampling uses 2,000 shared draws. Holm correction covers four tests. Intervals are pointwise.",
                        "٢٠٠٠ عينة مقترنة مع تصحيح هولم لأربعة اختبارات. النطاقات فردية.",
                      )}
              </p>
            </section>
          </div>
          <Stats
            values={[
              ["ROC AUC", fmt(m.auc)],
              ["AP", fmt(m.ap)],
              ["Brier", fmt(m.brier)],
              ["ECE", fmt(m.ece)],
            ]}
          />
          <section className="card">
            <h3>{t("Decision threshold", "عتبة القرار")}</h3>
            <div className="grid9">
              <Slider
                label={t("Risk cutoff %", "عتبة الخطر")}
                min={5}
                max={95}
                step={5}
                v={cut}
                set={threshold}
              />
              <Slider
                label={t("Missed churn weight", "وزن التسرب الفائت")}
                min={1}
                max={20}
                v={cost}
                set={price}
              />
            </div>
            <p aria-live="polite">{brief[3]}</p>
            <Table9
              heads={[
                "TP",
                "FP",
                "FN",
                "TN",
                t("Flagged", "محدد"),
                t("Recall", "الاستدعاء"),
              ]}
              rows={[
                [
                  matrix.tp,
                  matrix.fp,
                  matrix.fn,
                  matrix.tn,
                  matrix.tp + matrix.fp,
                  pct(matrix.tp / (matrix.tp + matrix.fn)),
                ],
              ]}
            />
            <small>
              {t(
                "Illustrative error weights. Exploring the test set cannot establish an optimal deployment threshold.",
                "أوزان توضيحية. استكشاف الاختبار لا يحدد عتبة مثلى للنشر.",
              )}
            </small>
          </section>
          <div className="grid9">
            <section className="card">
              <h3>{t("Baseline subgroup errors", "أخطاء المجموعات للمرجع")}</h3>
              <Table9
                heads={[
                  t("Group", "الفئة"),
                  "n",
                  t("Churn", "التسرب"),
                  "Brier",
                ]}
                rows={study.groups.map((g) => [
                  g.feature + " · " + g.level,
                  g.n,
                  pct(g.rate),
                  fmt(g.loss),
                ])}
              />
            </section>
            <section className="card">
              <h3>{t("Baseline stress test", "اختبار ضغط المرجع")}</h3>
              <Table9
                heads={[t("Feature", "السمة"), "σ", "Δ Brier"]}
                rows={study.stress.map((g) => [
                  g.field,
                  g.shift,
                  fmt(g.brier - baseline.brier),
                ])}
              />
            </section>
          </div>
        </>
      )}
      {tab === 1 && (
        <>
          <section className="card">
            <h3>{t("Training-only search", "بحث داخل التدريب")} · 16</h3>
            <p>
              {t(
                "Four feature sets, two ablations and ten Gaussian-process proposals. Expected improvement selects the next candidate. The two omission tests cannot win.",
                "أربع مجموعات سمات واختبارا حذف وعشرة مقترحات بعملية غاوسية. يحدد التحسن المتوقع المرشح التالي. اختبارات الحذف خارج الاختيار.",
              )}
            </p>
            <strong>
              {t("Selected", "المختار")} · {modes[study.selected.mode]} · C ={" "}
              {10 ** study.selected.power} · Brier {fmt(study.selected.brier)}
            </strong>
            <Slider
              label={t("Inspect trial", "فحص التجربة")}
              v={run + 1}
              min={1}
              max={16}
              set={(i) => trial(i - 1)}
            />
            <p>
              {modes[chosen.mode]} · C {fmt(10 ** chosen.power)} ·{" "}
              {t("Fold losses", "خسائر الطيات")}{" "}
              {chosen.folds.map(fmt).join(" / ")}
            </p>
            <Table9
              heads={[
                "#",
                t("Feature set", "مجموعة السمات"),
                "C",
                "CV Brier",
                "Δ",
              ]}
              rows={study.trials.map((x, i) => [
                i + 1,
                modes[x.mode],
                fmt(10 ** x.power),
                fmt(x.brier),
                fmt(x.brier - study.trials[0].brier),
              ])}
            />
          </section>
          <section className="card">
            <h3>{t("Resource profile", "استهلاك الموارد")}</h3>
            <Table9
              heads={[
                t("Model", "النموذج"),
                "Fit ms",
                "Batch ms",
                "Model KiB",
                "Matrices KiB",
              ]}
              rows={study.models.map((x, i) => [
                names[i],
                num(x.fitMs),
                num(x.batchMs),
                num(x.modelBytes / 1024),
                num(x.matrixBytes / 1024),
              ])}
            />
            <p>
              {t(
                "Batch times average five passes on the reference CPU. Matrix bytes exclude process overhead. Search time is excluded from the final fit.",
                "متوسط خمس دفعات على المعالج المرجعي. الذاكرة للمصفوفات فقط. لا يشمل التدريب وقت البحث.",
              )}
            </p>
          </section>
        </>
      )}
      {tab === 2 && (
        <>
          <div className="grid9">
            <section className="card">
              <h3>{t("Federated dropout", "غياب العملاء")}</h3>
              <div className="actions9">
                {study.federated.fits.map((x, i) => (
                  <button
                    key={i}
                    aria-pressed={drop === i}
                    onClick={() => choose(i)}
                  >
                    {pct(x.dropout)}
                  </button>
                ))}
              </div>
              <Trace9
                a={f.rounds.map((x) => x.brier)}
                b={study.federated.fits[0].rounds.map((x) => x.brier)}
                legend={t(
                  "Blue selected · orange no dropout · 24 rounds",
                  "الأزرق محدد · البرتقالي دون غياب · ٢٤ جولة",
                )}
              />
              <p>
                {t("Round 24", "الجولة ٢٤")} · {f.rounds[23].active}/6 · Brier{" "}
                {fmt(f.rounds[23].brier)}
              </p>
              <small>
                {t(
                  "Six simulated tenure groups. No privacy guarantee.",
                  "ست مجموعات محاكاة حسب المدة دون ضمان خصوصية.",
                )}
              </small>
            </section>
            <section className="card">
              <h3>{t("Continual learning", "التعلم المستمر")}</h3>
              <Trace9
                a={steps.map((x) => x.original)}
                b={steps.map((x) => x.shifted)}
                legend={t(
                  "Blue original · orange shifted Brier loss",
                  "الأزرق أصلي · البرتقالي خسارة بعد التحول",
                )}
              />
              <p>
                {t(
                  "Forgetting after label reversal",
                  "النسيان بعد عكس التسميات",
                )}{" "}
                · {fmt(study.stream.forgetting)}
              </p>
              <small>
                {t(
                  "24 batches per phase. Original → reverse above-average tenure labels → original.",
                  "٢٤ دفعة لكل مرحلة. أصلية ثم عكس التسميات للمدة فوق المتوسط ثم أصلية.",
                )}
              </small>
            </section>
          </div>
          <section className="card">
            <h3>{t("Synthetic data audit", "فحص البيانات الاصطناعية")}</h3>
            <Stats
              values={[
                [t("Matches", "تطابق"), study.synthetic.matches],
                ["Max KS", fmt(Math.max(...study.synthetic.ks))],
                ["Max Δr", fmt(study.synthetic.corrGap)],
                ["Brier", fmt(study.synthetic.brier)],
              ]}
            />
            <p>
              {t(
                "Shuffling each field within each outcome preserves individual distributions while breaking relationships. A logistic model trained on these rows was evaluated on the original test set. Zero exact matches cannot guarantee anonymity.",
                "خلط كل سمة داخل فئات النتيجة يحفظ التوزيعات ويغيّر العلاقات. اختبرنا نموذجاً لوجستياً على الاختبار الأصلي. غياب التطابق لا يضمن إخفاء الهوية.",
              )}
            </p>
          </section>
          <section className="card">
            <h3>{t("Cross-dataset transfer", "النقل بين البيانات")}</h3>
            <Table9
              heads={[
                t("Fit", "تدريب"),
                t("Test", "اختبار"),
                "n",
                "AUC",
                "Brier",
              ]}
              rows={study.transfer.map((x) => [
                x.source,
                x.target,
                x.n,
                fmt(x.auc),
                fmt(x.brier),
              ])}
            />
            <p>
              {t(
                "Only months of service and binary churn coding align. Study populations and observation windows differ.",
                "فقط مدة الخدمة بالأشهر وترميز التسرب الثنائي مشتركان. تختلف العينات وفترات الرصد.",
              )}
            </p>
          </section>
        </>
      )}
      {tab === 3 && (
        <section className="card">
          <h3>{t("Rolling forecast intervals", "نطاقات توقع متتابعة")}</h3>
          <p>
            {t(
              "World Bank mobile subscriptions per 100 people. Each forecast repeats the prior year. The preceding five years of pooled absolute errors set the interval radius.",
              "اشتراكات المحمول لكل مئة شخص. التوقع يكرر السنة السابقة. تحدد الأخطاء المطلقة لخمس سنوات ماضية نصف عرض النطاق.",
            )}
          </p>
          <div className="actions9">
            {[0.5, 0.8, 0.95].map((n) => (
              <button
                key={n}
                aria-pressed={nominal === n}
                onClick={() => level(n)}
              >
                {pct(n)}
              </button>
            ))}
          </div>
          <h2>{brief[5]}</h2>
          <Trace9
            a={forecast.map((x) => x.covered / x.n)}
            b={forecast.map(() => nominal)}
            legend={t(
              "Blue measured coverage · orange target · 2020–25",
              "الأزرق تغطية مرصودة · البرتقالي الهدف",
            )}
          />
          <Table9
            heads={[
              t("Year", "السنة"),
              t("Calibration n", "المعايرة"),
              "±",
              t("Inside", "ضمن النطاق"),
              "MAE",
            ]}
            rows={forecast.map((x) => [
              x.year,
              x.calibration,
              num(x.radius),
              x.covered + "/" + x.n,
              num(x.mae),
            ])}
          />
          <p>
            {t(
              "Shared shocks and time dependence limit coverage claims. No individual churn predictions enter this study.",
              "الصدمات المشتركة والارتباط الزمني يحدان من استنتاجات التغطية. لا يشمل التنبؤ الفردي.",
            )}
          </p>
        </section>
      )}
      {tab === 4 && (
        <section className="card">
          <h3>
            {t(
              "Orange Belgium · randomized assignment",
              "أورانج بلجيكا · تعيين عشوائي",
            )}
          </h3>
          <p>
            {t(
              "Four training PC1 strata. Call only strata where training churn was lower with assignment. Compare the held-out policies against no calls. Positive values indicate fewer churn events.",
              "أربع فئات حسب المكون الأول. تختار القاعدة فئات انخفض فيها التسرب بالتعيين في التدريب. قيم موجبة تعني تسرباً أقل.",
            )}
          </p>
          <Table9
            heads={[
              t("Policy", "السياسة"),
              t("Assigned", "تعيين"),
              t("Gain", "تحسن"),
              "95% CI",
            ]}
            rows={study.causal.policies.map((p, i) => [
              [t("None", "لا أحد"), t("All", "الجميع"), t("Rule", "القاعدة")][
                i
              ],
              pct(p.share),
              fmt(p.gain),
              interval(p.lo, p.hi),
            ])}
          />
          <p>{brief[7]}</p>
          <Slider
            label={t("Cost per contact", "تكلفة الاتصال")}
            v={contactCost}
            min={0}
            max={5}
            step={0.25}
            set={setContactCost}
          />
          <p aria-live="polite">{brief[8]}</p>
          <Table9
            heads={[
              t("Policy", "السياسة"),
              t("Value per 1,000", "قيمة لكل ألف"),
              "95% CI",
            ]}
            rows={study.causal.policies.map((p, i) => {
              const net = (v: number) =>
                num(1000 * (100 * v - contactCost * p.share));
              return [
                [t("None", "لا أحد"), t("All", "الجميع"), t("Rule", "القاعدة")][
                  i
                ],
                net(p.gain),
                "[" + net(p.lo) + ", " + net(p.hi) + "]",
              ];
            })}
          />
          <small>
            {t(
              "Hypothetical units. Value equals avoided churn times 100 less the cost of assigned calls. Intervals hold costs fixed.",
              "وحدات افتراضية. القيمة تساوي التسرب المتجنب مضروباً في ١٠٠ ناقص تكلفة الاتصالات المعينة. التكلفة ثابتة في النطاق.",
            )}
          </small>
          <h3>{t("Holdout overlap", "التداخل في الاختبار")}</h3>
          <Table9
            heads={[
              "PC1",
              t("Control", "ضبط"),
              t("Assigned", "تعيين"),
              t("Rule", "القرار"),
              "Δ",
            ]}
            rows={study.causal.groups.map((g) => [
              g.group,
              g.control,
              g.treated,
              g.call ? t("Call", "اتصال") : t("Skip", "تخط"),
              fmt(g.effect),
            ])}
          />
          <a href="#causal">{t("Open causal lab", "مختبر السببية")} ↗</a>
        </section>
      )}
      {tab === 5 && (
        <section className="card">
          <h3>{t("Reproduce on CPU", "إعادة التشغيل على المعالج")}</h3>
          <p>
            {t(
              "From a local checkout with requirements installed. Missing public study files download on first run. Only aggregate reports ship with the website.",
              "من نسخة محلية بعد تثبيت المتطلبات. يتم تنزيل الملفات العامة المفقودة في التشغيل الأول. تنشر النتائج الإجمالية فقط.",
            )}
          </p>
          <pre dir="ltr">python -m backend.scientist9 --verify</pre>
          <p>
            {t("Seed", "البذرة")} {study.seed} ·{" "}
            {Object.entries(study.versions)
              .map(([k, v]) => k + " " + v)
              .join(" · ")}
          </p>
          <Table9
            heads={[t("Input", "المدخل"), "SHA-256"]}
            rows={[
              ["scientist9.py", study.recipe],
              ...Object.entries(study.sources),
              ...study.splits.map((x, i) => [
                ["Train", "Validation", "Test"][i] + " · " + x.n,
                x.sha,
              ]),
            ]}
          />
          <p>
            <a href="https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/main/docs/V9.md">
              {t("Study protocol", "بروتوكول الدراسة")} ↗
            </a>
          </p>
        </section>
      )}
    </div>
  );
}
