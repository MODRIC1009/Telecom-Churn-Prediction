import world from "./world7.json";
import prices from "./prices7.json";
import { codes, Code } from "./catalog";

export const metrics = [
  [
    "Mobile subscriptions per 100 people",
    "اشتراكات الهاتف المحمول لكل 100 شخص",
  ],
  ["Fixed broadband per 100 people", "النطاق العريض الثابت لكل 100 شخص"],
  ["Internet users (%)", "مستخدمو الإنترنت (%)"],
  ["Mobile subscriptions (total)", "إجمالي اشتراكات الهاتف المحمول"],
  ["Population", "عدد السكان"],
  [
    "Mobile basket (% of monthly GNI per capita)",
    "سلة المحمول (% من نصيب الفرد الشهري من الدخل القومي)",
  ],
  [
    "Fixed basket (% of monthly GNI per capita)",
    "سلة الثابت (% من نصيب الفرد الشهري من الدخل القومي)",
  ],
];
export type Request8 = {
  metric: number;
  year: number;
  base: number;
  scope: Code[];
  sort: "level" | "change";
};
const aliases: Record<Code, RegExp> = {
  ARE: /\b(uae|emirates)\b|الإمارات|الامارات/,
  SAU: /\b(sau|ksa|saudi)\b|السعودية/,
  OMN: /\b(omn|oman)\b|عمان|عُمان/,
  KWT: /\b(kwt|kuwait)\b|الكويت/,
  QAT: /\b(qat|qatar)\b|قطر/,
  BHR: /\b(bhr|bahrain)\b|البحرين/,
};
export function interpret(raw: string, previous: Request8): Request8 | null {
  const q = raw
    .trim()
    .replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 1632))
    .toLowerCase();
  if (
    !q ||
    /churn|profit|revenue|tariff|forecast|predict|why|cause|operator|carrier|etisalat|du\b|zain|stc|ooredoo|تسرب|أرباح|توقع|لماذا|مشغل|إيراد/.test(
      q,
    )
  )
    return null;
  const vocab = new Set(
    "a the is are was were how many much what which who has had most show me compare rank by for from between to and in vs versus all gcc gulf markets countries uae united arab emirates saudi arabia sau ksa oman omn kuwait kwt qatar qat bahrain bhr price prices cost basket affordability affordable mobile fixed broadband internet users population subscriptions total growth change increase grew rise highest per people person data about قارن كم ما هي من بين إلى في وفي و مقابل الخليج دول أسواق الإمارات الامارات السعودية عمان الكويت قطر البحرين سعر سلة تكلفة المحمول محمول ثابت الثابت النطاق العريض الإنترنت الانترنت مستخدمو عدد السكان إجمالي اشتراكات نمو تغير ارتفاع".split(
      " ",
    ),
  );
  const terms =
    q
      .normalize("NFD")
      .replace(/[\u064b-\u0652]/g, "")
      .normalize("NFC")
      .match(/[\p{L}]+/gu) ?? [];
  if (
    terms.some(
      (w) => !vocab.has(w) && !(w.startsWith("و") && vocab.has(w.slice(1))),
    )
  )
    return null;
  if (/%|percent/.test(q)) return null;
  const years =
    q
      .replace(/per 100\b/g, "")
      .match(/\d+/g)
      ?.map(Number) ?? [];
  if (years.some((y) => y < 2000 || y > 2025) || years.length > 2) return null;
  const scope = codes.filter(
    (c) => aliases[c].test(q) || (c === "ARE" && /\bARE\b/.test(raw)),
  );
  const all = /gcc|gulf|الخليج/.test(q);
  const basket = /price|cost|basket|afford|سلة|سعر|تكلفة/.test(q);
  const fixed = /broadband|fixed|ثابت|عريض/.test(q);
  if (
    [
      fixed,
      /mobile|محمول/.test(q),
      /internet|إنترنت|انترنت/.test(q),
      /population|سكان/.test(q),
    ].filter(Boolean).length > 1 ||
    (basket && /population|سكان|internet|إنترنت|انترنت/.test(q))
  )
    return null;
  const metric = basket
    ? fixed
      ? 6
      : 5
    : fixed
      ? 1
      : /internet|إنترنت|انترنت/.test(q)
        ? 2
        : /population|سكان/.test(q)
          ? 4
          : /total|إجمالي/.test(q)
            ? 3
            : /mobile|subscriptions|محمول|اشتراكات/.test(q)
              ? 0
              : -1;
  const change =
    /change|growth|grew|rise|increase|تغير|نمو|ارتفاع/.test(q) ||
    years.length === 2;
  if (
    !all &&
    !scope.length &&
    metric < 0 &&
    !change &&
    !/^(and |in |وفي |في )?\d{4}\??$/.test(q)
  )
    return null;
  if (
    !years.length &&
    !scope.length &&
    !all &&
    metric < 0 &&
    change &&
    terms.length > 3
  )
    return null;
  const m = metric < 0 ? previous.metric : metric;
  const year = years.length
    ? Math.max(...years)
    : m >= 5
      ? 2025
      : previous.year;
  const base = years.length === 2 ? Math.min(...years) : year - 1;
  if (
    (m >= 5 && (year !== 2025 || change)) ||
    (change && base < 2000) ||
    base === year
  )
    return null;
  return {
    metric: m,
    year,
    base,
    scope: all ? codes : scope.length ? scope : previous.scope,
    sort: change ? "change" : "level",
  };
}
export function value(c: Code, y: number, k: number): number | null {
  if (k >= 5) return y === 2025 ? (prices.data[c][k - 5] ?? null) : null;
  return (world.data[c] as Record<number, (number | null)[]>)[y]?.[k] ?? null;
}
export function investigate({ metric: k, year, base, scope, sort }: Request8) {
  const rows = scope
    .map((c) => {
      const current = value(c, year, k),
        prior = value(c, base, k);
      const change =
        current === null || prior === null ? null : current - prior;
      return {
        c,
        current,
        prior,
        change,
        score: sort === "level" ? current : change,
      };
    })
    .sort((a, b) =>
      a.score === null
        ? b.score === null
          ? 0
          : 1
        : b.score === null
          ? -1
          : k >= 5
            ? a.score - b.score
            : b.score - a.score,
    );
  const observed = rows.filter((r) => r.score !== null);
  const source =
    k >= 5
      ? {
          link: prices.url,
          sha: prices.sha,
          updated: "2025",
          indicator: k === 5 ? "i271mb_5GB_GNI" : "i154_FBB5_GNI",
        }
      : {
          ...world.sources[k],
          indicator: world.sources[k].link
            .split("/indicator/")[1]
            .split("?")[0],
        };
  return { rows, observed, source };
}
function median(a: number[]) {
  const s = [...a].sort((x, y) => x - y);
  return (s[Math.floor(s.length / 2)] + s[Math.floor((s.length - 1) / 2)]) / 2;
}
export function monitor(year: number) {
  const checks = codes.flatMap((c) =>
    metrics.slice(0, 5).map((_, metric) => {
      const delta = (y: number) => {
        const end = value(c, y, metric),
          start = value(c, y - 1, metric);
        return end === null || start === null ? null : end - start;
      };
      const changes = Array.from({ length: 8 }, (_, i) =>
        delta(year - i - 1),
      ).filter((x): x is number => x !== null);
      const current = value(c, year, metric),
        change = delta(year);
      const typical = changes.length >= 5 ? median(changes) : null;
      const mad =
        typical === null
          ? null
          : median(changes.map((x) => Math.abs(x - typical)));
      const z =
        mad && change !== null && typical !== null
          ? (0.67448975 * (change - typical)) / mad
          : null;
      return {
        c,
        metric,
        current,
        change,
        typical,
        n: changes.length,
        mad,
        z,
        flag: z !== null && Math.abs(z) >= 3.5,
      };
    }),
  );
  return checks.sort((a, b) => Math.abs(b.z ?? 0) - Math.abs(a.z ?? 0));
}
