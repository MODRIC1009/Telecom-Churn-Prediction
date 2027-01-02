import { useMemo, useState, useEffect } from "react";
import dynamic from "next/dynamic";
import { scenario } from "../lib/cohorts";
import { Country } from "./common";
import { Code } from "../lib/catalog";
import { useT, pct, num, download } from "./common";
import { Stats, Slider } from "./five";
import deep from "../lib/deep6.json";
import train from "../lib/policy6.json";
import { arena, forecast, random, experiment } from "../lib/research6";
import Drift from "./drift6";
const City = dynamic(() => import("./city6"), { ssr: false });
const fixed = (x: number) => x.toFixed(4);
function Grid({ cols, rows }: { cols: string[]; rows: (string | number)[][] }) {
  return (
    <div className="sheet5">
      <table>
        <thead>
          <tr>
            {cols.map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function Plot({ series, labels }: { series: number[][]; labels: string[] }) {
  const all = series.flat(),
    lo = Math.min(...all),
    hi = Math.max(...all),
    colors = ["#2875ed", "#13aa94", "#ed8c39", "#ab6cec"];
  return (
    <>
      <svg
        className="chart5"
        viewBox="0 0 660 205"
        role="img"
        aria-label={labels.join(", ")}
      >
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i}>
            <path
              d={"M70 " + (20 + i * 40) + "h570"}
              stroke="currentColor"
              opacity=".12"
            />
            <text
              x={64}
              textAnchor="end"
              direction="ltr"
              y={24 + i * 40}
              fill="currentColor"
              fontSize={13}
            >
              {num(hi - (i * (hi - lo)) / 4)}
            </text>
          </g>
        ))}
        {series.map((s, j) => (
          <polyline
            key={j}
            points={s
              .map((v, i) =>
                [
                  70 + (i * 570) / (s.length - 1),
                  180 - (160 * (v - lo)) / (hi - lo || 1),
                ].join(","),
              )
              .join(" ")}
            stroke={colors[j]}
            strokeWidth={3}
            fill="none"
          />
        ))}
      </svg>
      <div className="flex5">
        {labels.map((l, i) => (
          <span key={l}>
            <b style={{ color: colors[i] }}>● </b>
            {l}
          </span>
        ))}
      </div>
    </>
  );
}
function Knobs({
  spec,
  values,
  update,
}: {
  spec: [string, number, number, number?][];
  values: number[];
  update: (v: number[]) => void;
}) {
  return (
    <div className="flex5">
      {spec.map(([label, min, max, step], i) => (
        <Slider
          key={label}
          {...{ label, min, max, step }}
          v={values[i]}
          set={(n) => update(values.map((v, j) => (i === j ? n : v)))}
        />
      ))}
    </div>
  );
}
function Save({ file, value }: { file: string; value: unknown }) {
  const t = useT();
  return (
    <button
      onClick={() =>
        download(
          file + ".json",
          new Blob([JSON.stringify(value, null, 2)], {
            type: "application/json",
          }),
        )
      }
    >
      {t("Download report", "تنزيل التقرير")} ↓
    </button>
  );
}
function Synthetic({ code, pick }: { code: Code; pick: (c: Code) => void }) {
  const t = useT(),
    [precision, change] = useState(6);
  const a = useMemo(() => scenario(code, 55, 0, 42), [code]);
  const hist = train.tenure.map(() => 0),
    groups = new Map<string, number>();
  for (const row of a.rows) {
    const [, , months, bill, contract, service] = row.split(",");
    hist[Math.floor((+months - 1) / 12)]++;
    const k = [
      Math.floor((+months - 1) / precision),
      Math.floor(+bill / 10),
      contract,
      service,
    ].join("/");
    groups.set(k, (groups.get(k) || 0) + 1);
  }
  const distance =
    hist.reduce(
      (acc, x, i) => acc + Math.abs(x / a.rows.length - train.tenure[i] / 4225),
      0,
    ) / 2;
  const rare = [...groups.values()]
    .filter((n) => n < 5)
    .reduce((s, n) => s + n, 0);
  return (
    <>
      <h3>{t("Synthetic data audit", "تقييم البيانات الاصطناعية")}</h3>
      <div className="flex5">
        <Country code={code} onChange={pick} />
        <Slider
          min={1}
          max={12}
          label={t("Tenure bin in months", "فترة التجميع بالأشهر")}
          v={precision}
          set={change}
        />
      </div>
      <Stats
        values={[
          [t("Tenure TV distance", "مسافة التوزيع"), fixed(distance)],
          [t("Small groups", "المجموعات الصغيرة"), pct(rare / a.rows.length)],
          [
            t("Singletons", "مجموعات فردية"),
            [...groups.values()].filter((n) => n === 1).length,
          ],
        ]}
      />
      <small>
        {t(
          "Annual tenure histogram versus the IBM training reference. Small groups contain fewer than five synthetic accounts after grouping by tenure, ten-unit bill band, service and contract. This is a uniqueness diagnostic, not a reidentification estimate.",
          "مقارنة مدة الاشتراك مع عينة التدريب. تجمع السجلات الاصطناعية حسب المدة والفاتورة والخدمة والعقد. ليست تقديراً لإعادة تحديد الهوية.",
        )}
      </small>
      <a href="#cohorts">{t("Open subscriber simulator", "فتح المحاكاة")}</a>
    </>
  );
}
function Competing() {
  const t = useT(),
    [v, set] = useState([1.5, 0.6, 36]),
    [choice, other, months] = v;
  const remaining = (1 - (choice + other) / 100) ** months;
  const a = ((1 - remaining) * choice) / (choice + other || 1);
  return (
    <>
      <h3>{t("Competing exits · hypothetical", "أسباب متنافسة افتراضية")}</h3>
      <Knobs
        spec={[
          [t("Switching % / month", "الانتقال شهرياً"), 0, 5, 0.1],
          [t("Other exits % / month", "أسباب أخرى شهرياً"), 0, 5, 0.1],
          [t("Horizon", "الأفق"), 1, 72],
        ]}
        values={v}
        update={set}
      />
      <Stats
        values={[
          [t("Switched provider", "تغيير المشغل"), pct(a)],
          [t("Other exits", "مغادرات أخرى"), pct(1 - remaining - a)],
          [t("Still active", "نشط"), pct(remaining)],
        ]}
      />
      <small>
        {t(
          "Two mutually exclusive monthly hazards held constant. Changing providers is a simulated migration. The IBM records have no cause labels.",
          "معدلان افتراضيان ثابتان شهرياً. السجلات بلا تسميات للأسباب.",
        )}
      </small>
    </>
  );
}
function Neural() {
  const t = useT(),
    [v, set] = useState([90, 24, 2, 25, 0]),
    [level, month, stress, fair, size] = v,
    c = deep.sets[level - 80];
  const labels = ["Monthly", "Annual", "Two years"];
  const rows = Object.entries(deep.models).sort(([, a], [, b]) => {
    const rank = (m: typeof a) =>
      m.brier +
      (m.ageGap * fair) / 100 +
      size * 0.0001 * Math.log10(m.parameters);
    return rank(a) - rank(b);
  });
  return (
    <>
      <section className="card">
        <span className="pill5">IBM · 4,225 / 1,409 / 1,409</span>
        <h2>{t("Which models generalize?", "مقارنة أداء النماذج")}</h2>
        <Grid
          cols={[
            t("Model", "النموذج"),
            "AUC",
            "AP",
            "Brier",
            t("Age gap", "فجوة العمر"),
            t("Parameters", "المعاملات"),
          ]}
          rows={rows.map(([name, a]) => [
            name,
            fixed(a.auc),
            fixed(a.ap),
            fixed(a.brier),
            pct(a.ageGap),
            num(a.parameters),
          ])}
        />
        <Knobs
          spec={[
            [t("Age gap weight %", "وزن الفجوة"), 0, 100],
            [t("Size penalty", "تكلفة الحجم"), 0, 100],
          ]}
          values={v.slice(3)}
          update={(a) => set([...v.slice(0, 3), ...a])}
        />
        <small>
          {t(
            "Sorted by Brier plus weighted worst senior-group calibration error and a size penalty. One fixed split. The graph uses account similarity. The stack fits validation predictions. Changing this order never promotes a model.",
            "ترتيب حسب درجة براير وفجوة المعايرة والحجم. الرسم البياني لتشابه الحسابات. لا تؤدي التغييرات لترقية النموذج.",
          )}
        </small>
        <Stats
          values={[
            [
              t("Wide disagreements", "اختلافات كبيرة"),
              deep.disagreement + " / " + deep.test,
            ],
            [
              t("Mean 95% posterior width", "عرض النطاق البايزي"),
              pct(deep.credible),
            ],
          ]}
        />
        <Save file="benchmark" value={{ ...deep, settings: v }} />
      </section>
      <section className="card">
        <h2>{t("Split conformal prediction", "التنبؤ التوافقي")}</h2>
        <div className="flex5">
          <Slider
            label={t("Target coverage %", "نسبة التغطية")}
            v={level}
            min={80}
            max={99}
            set={(a) => set([a, ...v.slice(1)])}
          />
        </div>
        <Stats
          values={[
            [t("Observed coverage", "التغطية"), pct(c.coverage)],
            [t("Both labels", "كلا الخيارين"), c.both],
            [t("Empty sets", "مجموعة فارغة"), c.empty],
            [t("Score cutoff", "الحد"), fixed(c.q)],
          ]}
        />
        <small>
          {t(
            "The logistic model includes a label when its probability is at least",
            "يُدرج التصنيف عندما يكون الاحتمال على الأقل",
          )}{" "}
          {pct(1 - c.q)}.{" "}
          {t(
            "Coverage assumes exchangeable observations. It is marginal, with no guarantee for a specific customer or region.",
            "التغطية إجمالية وليست ضماناً لكل عميل أو بلد.",
          )}
        </small>
      </section>
      <section className="card">
        <h2>{t("Reconstructed survival by contract", "البقاء حسب العقد")}</h2>
        <Plot
          series={deep.km.map((s) => s.map((r) => 100 * r[2]))}
          labels={labels}
        />
        <div className="flex5">
          <Slider
            label={t("Month", "الشهر")}
            v={month}
            max={72}
            set={(a) => set([level, a, ...v.slice(2)])}
          />
        </div>
        <Grid
          cols={[
            t("Contract", "العقد"),
            t("At risk", "معرضون"),
            t("Events", "أحداث"),
            "KM",
          ]}
          rows={deep.km.map((s, i) => [
            labels[i],
            s[month][0],
            s[month][1],
            pct(s[month][2]),
          ])}
        />
        <small>
          {t(
            "Illustration only. Tenure substitutes for duration and active accounts are treated as censored. This snapshot cannot identify true event timing, competing causes or future survival.",
            "شرح تعليمي فقط. مدة الاشتراك بديل زمني. لا تتوفر أسباب المغادرة أو التواريخ الفعلية.",
          )}
        </small>
      </section>
      <section className="card">
        <Competing />
      </section>
      <section className="card">
        <h2>{t("Stress the numeric inputs", "اختبار المدخلات")}</h2>
        <div className="flex5">
          <Slider
            label={t("Stress step", "درجة الاختبار")}
            max={7}
            v={stress}
            set={(a) => set([level, month, a, fair, size])}
          />
        </div>
        <Stats
          values={[
            [
              "Brier · " + pct(deep.stress[stress][0]) + " missing",
              fixed(deep.stress[stress][1]),
            ],
            [
              "Brier · ±" + deep.stress[stress][0] + " σ",
              fixed(deep.stress[stress][2]),
            ],
          ]}
        />
        <small>
          {t(
            "Mean imputation versus a label-informed worst-direction shift of standardized numeric features. Artificial sensitivity test only.",
            "تعويض بالمتوسط مقابل إزاحة رقمية افتراضية بالاتجاه الأسوأ.",
          )}
        </small>
      </section>
    </>
  );
}
function Policies() {
  const t = useT(),
    [v, set] = useState([3, 8, 16, 1]),
    rows = useMemo(() => arena(v[0], v[1], v[2], v[3]), [v]);
  return (
    <section className="card">
      <span className="pill5">
        {t("1,500 synthetic accounts", "١٥٠٠ حساب اصطناعي")}
      </span>
      <h2>{t("Compete with a trained policy", "نافس سياسة مدربة")}</h2>
      <Knobs
        spec={[
          [t("Credits per account", "الرصيد"), 0, 3],
          [t("Months", "الأشهر"), 1, 24],
          [t("Monthly margin", "الهامش"), 5, 40],
          [t("Your action", "قرارك"), 0, 2],
        ]}
        values={v}
        update={set}
      />
      <p>
        {t(
          "0 · no offer. 1 · low offer costs one credit and two units. 2 · high offer costs three credits and eight units. A fixed action repeats while affordable.",
          "٠ بلا عرض. ١ عرض منخفض مقابل نقطة ووحدتين. ٢ عرض كبير مقابل ثلاث نقاط وثماني وحدات.",
        )}
      </p>
      {rows.map((r) => (
        <div key={r.name} className="bar5">
          <strong>{r.name}</strong>
          <i>
            <i style={{ width: pct(r.alive) }} />
          </i>
          <b>{pct(r.alive)}</b>
        </div>
      ))}
      <Grid
        cols={["Policy", "Net / account", "Total spend", "Retained"]}
        rows={rows.map((r) => [r.name, num(r.net), num(r.spent), pct(r.alive)])}
      />
      <small>
        {t(
          "All policies face matching shocks. Thompson sampling updates a contextual Beta posterior. DQN was trained at margin 16. Simulated rewards and transitions are assumptions.",
          "تتعرض السياسات لصدمات متطابقة. تدرب النموذج عند هامش ١٦. النتائج محاكاة.",
        )}
      </small>
      <h3>{t("One-step randomized replay", "تقييم عشوائي لخطوة واحدة")}</h3>
      <Grid
        cols={["Policy", "IPS", "± 95%"]}
        rows={Object.entries(train.ips).map(([k, a]) => [
          k,
          num(a[0]),
          num(a[1]),
        ])}
      />
      <small>
        {t(
          "Fixed synthetic audit of 18,000 assignments at full budget. This estimates one-step rewards only and does not change with the sliders.",
          "تقييم اصطناعي ثابت لخطوة واحدة فقط.",
        )}
      </small>
      <details>
        <summary>{t("Inspect DQN decisions", "قرارات النموذج")}</summary>
        <Grid
          cols={["Risk", "Segment", "0", "1", "2", "3"]}
          rows={train.policy.flatMap((r, i) =>
            r.map((actions, j) => [
              ["Low", "Mid", "High"][i],
              ["Moderate", "Responsive", "Adverse"][j],
              ...actions,
            ]),
          )}
        />
        <small>
          {t(
            "Columns are remaining credits. Cells show the action chosen by the trained network.",
            "الأعمدة للرصيد المتبقي والخلايا للإجراء المختار.",
          )}
        </small>
      </details>
      <Save file="policy" value={{ settings: v, rows }} />
    </section>
  );
}
function Privacy({ code, pick }: { code: Code; pick: (c: Code) => void }) {
  const t = useT(),
    [v, set] = useState([12, 1, 1]),
    [round, epsilon, seed] = v,
    draw = random(75431 * seed);
  const noisy = train.clients.map(([n, y], i) => {
    const u = draw() - 0.5;
    const release = Math.round(
      Math.min(
        n,
        Math.max(
          0,
          y - (Math.sign(u) * Math.log(1 - 2 * Math.abs(u))) / epsilon,
        ),
      ),
    );
    return [i + 1, n, y, release, Math.abs(y - release)];
  });
  return (
    <section className="card">
      <h2>{t("Federated averaging", "المتوسط الاتحادي")}</h2>
      <p>
        {t(
          "Six simulated clients split the IBM training sample by tenure. Three local gradient steps per round. No geographic ownership is implied.",
          "ستة عملاء افتراضيين حسب مدة الاشتراك. ثلاث خطوات محلية في كل جولة.",
        )}
      </p>
      <Plot
        series={[train.federated, train.central].map((a) => a.map((b) => b[1]))}
        labels={["FedAvg Brier", "Central Brier"]}
      />
      <div className="flex5">
        <Slider
          label={t("Round", "الجولة")}
          v={round}
          set={(a) => set([a, epsilon, seed])}
          max={30}
          min={1}
        />
      </div>
      <Stats
        values={[
          ["FedAvg AUC", fixed(train.federated[round - 1][0])],
          ["Central AUC", fixed(train.central[round - 1][0])],
        ]}
      />
      <h3>{t("Privacy and accuracy", "الخصوصية والدقة")}</h3>
      <Knobs
        spec={[
          ["Epsilon", 0.1, 4, 0.1],
          [t("Simulation seed", "البذرة"), 1, 100],
        ]}
        values={[epsilon, seed]}
        update={(a) => set([round, ...a])}
      />
      <Grid
        cols={["Client", "N", "Events", "Noisy count", "|Error|"]}
        rows={noisy}
      />
      <small>
        {t(
          "Seeded Laplace demonstration with sensitivity one for a single label change. Smaller epsilon adds more noise. Exact aggregates are visible. This demonstration provides no privacy guarantee or secure aggregation.",
          "محاكاة لضوضاء لابلاس. القيم الأصلية ظاهرة ولا يوجد ضمان خصوصية.",
        )}
      </small>
      <Synthetic {...{ code, pick }} />
      <Save file="privacy" value={{ round, epsilon, seed, noisy }} />
    </section>
  );
}
function Experiments() {
  const t = useT(),
    [v, set] = useState([1000, 80, 1000, 100, 1]);
  const result = useMemo(() => experiment(v[0], v[1], v[2], v[3], v[4]), [v]);
  return (
    <section className="card">
      <h2>{t("Compare two conversion rates", "مقارنة نسبتي التحويل")}</h2>
      <Knobs
        spec={[
          ["A · N", 100, 5000, 100],
          ["A · events", 0, v[0]],
          ["B · N", 100, 5000, 100],
          ["B · events", 0, v[2]],
          [t("Comparisons", "المقارنات"), 1, 30],
        ]}
        values={v}
        update={(a) =>
          set([a[0], Math.min(a[1], a[0]), a[2], Math.min(a[3], a[2]), a[4]])
        }
      />
      <Stats
        values={[
          [t("B minus A", "الفرق"), pct(result.delta)],
          ["P(B > A)", pct(result.win)],
          ["p", fixed(result.prob)],
          ["Bonferroni", fixed(result.corrected)],
          ["95% bootstrap", pct(result.lo) + " … " + pct(result.hi)],
          [
            t("Approx. N per arm", "حجم كل مجموعة"),
            result.needed ? num(result.needed) : "—",
          ],
        ]}
      />
      <p>
        {t(
          "Independent samples. Two-sided pooled z test, uniform Beta priors and 4,000 seeded draws. Equal-arm planning uses 80% power and 5% significance at the observed difference.",
          "عينات مستقلة واختبار ثنائي الطرف و٤٠٠٠ سحبة. تقدير الحجم عند قوة ٨٠٪ ومستوى ٥٪.",
        )}
      </p>
      {Math.min(v[1], v[3], v[0] - v[1], v[2] - v[3]) < 10 && (
        <p role="alert">
          {t(
            "Sparse outcomes. Normal approximations may be unreliable.",
            "عدد أحداث قليل. التقريب الطبيعي قد لا يكون موثوقاً.",
          )}
        </p>
      )}
      <Save file="experiment" value={{ settings: v, result }} />
    </section>
  );
}
const run = (v: number[]) =>
  forecast(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
function Strategy() {
  const t = useT(),
    start = [32, 30, 6, 2, 85, 2, 5, 22],
    [v, set] = useState(start),
    [saved, pin] = useState(start);
  const labels = [
    t("Price", "السعر"),
    t("Competitor", "المنافس"),
    t("Retention spend", "الاستبقاء"),
    t("Infrastructure M", "البنية بالمليون"),
    "CAC",
    t("New products", "منتجات جديدة"),
    t("Stress", "الضغط"),
    t("Market share %", "الحصة %"),
  ];
  const a = useMemo(() => run(v), [v]),
    b = useMemo(() => run(saved), [saved]);
  const [results, solve] = useState<string[]>([]);
  return (
    <section className="card">
      <span className="pill5">800 × 5 · Monte Carlo</span>
      <h2>{t("Five-year strategy comparison", "مقارنة خمسية")}</h2>
      <Knobs
        spec={labels.map((l, i) => [
          l,
          [18, 18, 0, 0, 40, 0, 0, 5][i],
          [55, 55, 30, 20, 200, 10, 40, 60][i],
        ])}
        values={v}
        update={(a) => {
          set(a);
          solve([]);
        }}
      />
      <div className="flex5">
        <button onClick={() => pin(v)}>
          {t("Pin baseline", "تثبيت المقارنة")}
        </button>
        <button
          onClick={() => {
            set(start);
            solve([]);
          }}
        >
          {t("Reset", "إعادة")}
        </button>
        <button
          className="primary"
          onClick={() => {
            const list = labels
              .map((l, i) => {
                const w = v.slice();
                w[i] += 1;
                return { l, g: run(w).bands[4][1] - a.bands[4][1] };
              })
              .sort((a, b) => Math.abs(b.g) - Math.abs(a.g));
            const options = [0, 5, 10, 15, 20, 25, 30]
              .map((r) => {
                const w = v.slice();
                w[2] = r;
                return { r, p: run(w).bands[4][1] };
              })
              .sort((a, b) => b.p - a.p);
            solve([
              t("Best median retention spend", "أفضل إنفاق") +
                ": " +
                options[0].r,
              ...list.map((x) => x.l + " +1 → " + num(x.g) + " M"),
            ]);
          }}
        >
          {t("Optimize and stress test", "التحسين واختبار الضغط")}
        </button>
      </div>
      <Stats
        values={[
          [t("Median NPV", "الوسيط"), num(a.bands[4][1]) + " M"],
          [
            t("vs baseline", "مقارنة بالأساس"),
            num(a.bands[4][1] - b.bands[4][1]) + " M",
          ],
          [t("Loss probability", "احتمال الخسارة"), pct(a.negative)],
          [t("Final share", "الحصة النهائية"), pct(a.share)],
        ]}
      />
      <Plot
        series={[0, 1, 2]
          .map((j) => a.bands.map((r) => r[j]))
          .concat([b.bands.map((r) => r[1])])}
        labels={["P05", "P50", "P95", "Baseline P50"]}
      />
      <Grid
        cols={["Year", "P05", "P50", "P95", "Baseline"]}
        rows={a.bands.map((r, i) => [i + 1, ...r.map(num), num(b.bands[i][1])])}
      />
      {results.length > 0 && <p className="panel5">{results.join(" · ")}</p>}
      <small>
        {t(
          "Hypothetical one-million-account market. Discounted at 8%. Values in millions of model units. Sensitivities change one input at a time. Optimization checks retention in steps of five.",
          "سوق افتراضي لمليون حساب بخصم ٨٪. القيم بملايين الوحدات الافتراضية.",
        )}
      </small>
      <Save file="strategy" value={{ settings: v, saved, a, b, results }} />
    </section>
  );
}
export default function Six({
  id,
  code,
  pick,
}: {
  id: string;
  code: Code;
  pick: (c: Code) => void;
}) {
  const t = useT(),
    [accent, color] = useState("#2264d7"),
    [key, bind] = useState("k"),
    [compact, dense] = useState(false);
  useEffect(() => {
    try {
      const v = JSON.parse(localStorage.getItem("six") || "null");
      if (v) {
        color(v.accent);
        bind(v.key);
        dense(v.compact);
      }
    } catch {}
  }, []);
  useEffect(() => {
    const listener = (e: KeyboardEvent) => {
      if (e.altKey && e.key.toLowerCase() === key) {
        e.preventDefault();
        dense((v) => !v);
      }
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, [key]);
  function change(a: string, k: string, c: boolean) {
    color(a);
    bind(k);
    dense(c);
    try {
      localStorage.setItem(
        "six",
        JSON.stringify({ accent: a, key: k, compact: c }),
      );
    } catch {}
  }
  return (
    <div
      className={"five six " + (compact ? "dense6" : "")}
      style={{ "--six": accent } as React.CSSProperties}
    >
      <div className="bar6">
        <strong>06 / {t("Research edition", "نسخة الأبحاث")}</strong>
        <input
          aria-label="Accent"
          type="color"
          value={accent}
          onChange={(e) => change(e.target.value, key, compact)}
        />
        <button onClick={() => change(accent, key, !compact)}>
          {t("Compact", "مضغوط")}
        </button>
        <select
          value={key}
          aria-label="Compact shortcut"
          onChange={(e) => change(accent, e.target.value, compact)}
        >
          {["k", "j", "u"].map((k) => (
            <option value={k} key={k}>
              Alt + {k.toUpperCase()}
            </option>
          ))}
        </select>
      </div>
      {id === "terrain" ? (
        <City {...{ code, pick }} />
      ) : id === "neural" ? (
        <Neural />
      ) : id === "policy" ? (
        <Policies />
      ) : id === "privacy" ? (
        <Privacy {...{ code, pick }} />
      ) : id === "tests" ? (
        <Experiments />
      ) : id === "drift" ? (
        <Drift />
      ) : (
        <Strategy />
      )}
      <a href="https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/main/docs/V6.md">
        {t("Methods and data provenance", "المنهجية والمصادر")} ↗
      </a>
    </div>
  );
}
