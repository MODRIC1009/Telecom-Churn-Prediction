// Exact enumeration on a two-offer grid. Disjoint audiences, one offer per eligible person.
export function frontier(
  budget: number,
  capacity: number,
  downside: number,
  frequency: number,
) {
  const plans: {
    a: number;
    b: number;
    spend: number;
    saves: number;
    profit: number;
    floor: number;
    reach: number;
  }[] = [];
  for (let a = 0; a <= 5000 && a * 20 <= budget; a += 100) {
    for (
      let b = 0;
      b <= 3000 && a * 20 + b * 12 <= budget && (a + b) * frequency <= capacity;
      b += 100
    ) {
      const spend = a * 20 + b * 12,
        saves = 0.08 * a + 0.055 * b;
      const profit = 350 * 0.08 * a + 300 * 0.055 * b - spend;
      const floor =
        350 * Math.max(0, 0.08 - downside / 100) * a +
        300 * Math.max(0, 0.055 - downside / 200) * b -
        spend;
      plans.push({ a, b, spend, saves, profit, floor, reach: a + b });
    }
  }
  const efficient = plans.filter(
    (p) =>
      !plans.some(
        (q) =>
          q.profit >= p.profit &&
          q.floor >= p.floor &&
          q.reach >= p.reach &&
          (q.profit > p.profit || q.floor > p.floor || q.reach > p.reach),
      ),
  );
  return efficient.sort((x, y) => y.profit - x.profit);
}
export function lifecycle(v: number[]) {
  const [
    bill,
    tenure,
    competitor,
    quality,
    calls,
    discount,
    loyalty,
    renewal,
    usage,
  ] = v;
  const hazard = (month: number, offer: boolean) =>
    Math.min(
      0.7,
      Math.max(
        0.001,
        0.024 +
          (bill * (offer ? 1 - discount / 100 : 1) - competitor) * 0.00035 +
          (5 - quality) * 0.003 +
          calls * 0.004 -
          Math.min(60, tenure + month) * 0.00018 +
          (usage < 5 ? 0.006 : 0) -
          (offer ? loyalty * 0.0004 : 0) +
          ((tenure + month) % 12 === 0
            ? offer
              ? 0.03 - 0.005 * renewal
              : 0.03
            : 0),
      ),
    );
  let a = 1,
    b = 1,
    base = 0,
    deal = -renewal;
  return Array.from({ length: 36 }, (_, i) => {
    const month = i + 1;
    a *= 1 - hazard(month, false);
    b *= 1 - hazard(month, true);
    const d = 1.08 ** (month / 12);
    base += (a * (bill * 0.55)) / d;
    deal += (b * (bill * (0.55 - discount / 100) - loyalty)) / d;
    return { month, baseline: a, offer: b, base, deal, delta: deal - base };
  });
}
