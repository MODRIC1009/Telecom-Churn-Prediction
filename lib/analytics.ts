import study from "./experiments.json";
export type Observation = { month: number; events: number; censored: number };
export function survival(rows: Observation[]) {
  if (!rows.length || rows.length > 1200) throw Error("rows");
  let risk = 0;
  for (const [i, r] of rows.entries()) {
    if (
      !Number.isInteger(r.month) ||
      r.month <= 0 ||
      r.month > 1200 ||
      (i && r.month <= rows[i - 1].month)
    )
      throw Error("month");
    for (const v of [r.events, r.censored]) {
      if (!Number.isInteger(v) || v < 0 || v > 1e8) throw Error("count");
      risk += v;
    }
  }
  if (!risk) throw Error("empty");
  let s = 1,
    greenwood = 0;
  return rows.map(({ month, events, censored }) => {
    if (!risk) throw Error("empty");
    const n = risk;
    s *= 1 - events / n;
    if (n > events) greenwood += events / (n * (n - events));
    risk -= events + censored;
    const delta = s * Math.sqrt(greenwood) * 1.96;
    return {
      month,
      n,
      events,
      censored,
      s,
      lo: Math.max(0, s - delta),
      hi: Math.min(1, s + delta),
    };
  });
}
export function value(
  hazard: number,
  months: number,
  margin: number,
  annual: number,
  cac: number,
) {
  let active = 1,
    pv = 0;
  return Array.from({ length: months }, (_, i) => {
    active *= 1 - hazard / 100;
    pv += (active * margin) / Math.pow(1 + annual / 100, (i + 1) / 12);
    return { month: i + 1, active, net: pv - cac };
  });
}
export type Offer = { cap: number; cost: number; lift: number; margin: number };
export function allocate(offers: Offer[], budget: number) {
  if (
    !Number.isInteger(budget) ||
    budget < 0 ||
    budget > 200000 ||
    offers.length > 6
  )
    throw Error("budget");
  // Binary decomposition of bounded counts into 0/1 knapsack items.
  const items = offers.flatMap(({ cap, cost, lift, margin }, i) => {
    if (
      !Number.isInteger(cap) ||
      cap < 0 ||
      cap > 100000 ||
      !Number.isInteger(cost) ||
      cost < 1 ||
      !Number.isFinite(lift) ||
      lift < 0 ||
      lift > 100 ||
      !Number.isFinite(margin) ||
      margin < 0
    )
      throw Error("offer");
    const gain = Math.round(margin * lift) - cost * 100;
    const out = [];
    for (let n = 1; cap > 0 && gain > 0; n *= 2) {
      const count = Math.min(n, cap);
      cap -= count;
      out.push({ i, count, w: cost * count, g: gain * count });
    }
    return out;
  });
  const dp = new Float64Array(budget + 1);
  const decisions = items.map(({ w, g }) => {
    const take = new Uint8Array(budget + 1);
    for (let b = budget; b >= w; b--)
      if (dp[b - w] + g > dp[b]) {
        dp[b] = dp[b - w] + g;
        take[b] = 1;
      }
    return take;
  });
  let b = budget;
  while (b && dp[b - 1] === dp[b]) b--;
  const counts = offers.map(() => 0);
  for (let j = items.length - 1; j >= 0; j--)
    if (decisions[j][b]) {
      counts[items[j].i] += items[j].count;
      b -= items[j].w;
    }
  const spend = counts.reduce((s, n, i) => s + n * offers[i].cost, 0);
  const saves = counts.reduce((s, n, i) => s + (n * offers[i].lift) / 100, 0);
  return { counts, spend, saves, gain: dp[budget] / 100 };
}
export function drift(scores: number[]) {
  const ref = study.reference;
  const total = ref.reduce((a, b) => a + b, 0);
  const bins = ref.map(() => 0);
  for (const v of scores) {
    if (!Number.isFinite(v) || v < 0 || v > 1) throw Error("score");
    bins[Math.min(9, Math.floor(v * 10))]++;
  }
  const changes = bins.map((n, i) => {
    const p = (ref[i] + 0.5) / (total + 5),
      q = (n + 0.5) / (scores.length + 5);
    return { reference: p, batch: q, term: (q - p) * Math.log(q / p) };
  });
  return {
    bins: changes,
    js: changes.reduce(
      (a, { reference: p, batch: q }) =>
        a +
        (p * Math.log2((2 * p) / (p + q)) + q * Math.log2((2 * q) / (p + q))) /
          2,
      0,
    ),
    psi: changes.reduce((a, b) => a + b.term, 0),
  };
}

const normalize = (s: string) =>
  s
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[\u064B-\u065F\u0640]/g, "")
    .replace(/[أإآ]/g, "ا")
    .replace(/ة/g, "ه");
const tokenSet = (s: string) => new Set(normalize(s).split(" "));
const pos = tokenSet(
  "good great excellent fast helpful happy reliable smooth amazing satisfied love best perfect سريع سريعة رائع رائعة ممتاز ممتازة شكرا جيد جيدة راضي مبسوط احب متعاون مميز",
);
const neg = tokenSet(
  "poor bad slow outage broken expensive terrible rude worst awful unstable disappointed overcharged hate useless disconnect disconnects dropping بطيء بطيئة سيء سيئة سيئ سيئه ضعيف ضعيفة غالي غالية انقطاع عطل مشكلة مشاكل متقطع اسوأ",
);
const flip = tokenSet("not never no hardly غير ليس لا مو مش مب");
const topics = [
  "network internet signal coverage wifi 5g data call calls connection شبكة الشبكة نت النت انترنت الانترنت تغطية التغطية اتصال الاتصال",
  "price pricing cost expensive plan package offer سعر السعر اسعار الاسعار باقة الباقة عرض غالي غالية",
  "bill billing refund payment invoice charge charged overcharged فاتورة الفاتورة دفع الدفع خصم رصيد الرصيد",
  "support agent help service customer خدمة الخدمة العملاء دعم الدعم موظف",
  "roaming travel abroad تجوال التجوال سفر",
  "cancel cancelled cancellation switch port leave الغاء إلغاء نقل تحويل",
].map(tokenSet);
export function feedback(text: string) {
  const words = normalize(text).match(/[\p{L}\d]+/gu) ?? [];
  let sign = 0;
  const matches: string[] = [];
  words.forEach((w, i) => {
    let n = Number(pos.has(w)) - Number(neg.has(w));
    if (n) {
      if (words.slice(Math.max(0, i - 2), i).some((x) => flip.has(x))) n = -n;
      matches.push(w);
      sign += n;
    }
  });
  return {
    label: sign > 0 ? 1 : sign < 0 ? -1 : 0,
    matches,
    topics: topics
      .map((s, i) => (words.some((w) => s.has(w)) ? i : -1))
      .filter((x) => x >= 0),
  };
}
