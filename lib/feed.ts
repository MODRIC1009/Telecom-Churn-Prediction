import { plans } from "./plans";
import { passList } from "./passes";
const expected = new Set(
  [...plans, ...passList].map((p) => p.url.split("#")[0]),
);
export function applyReport(raw: unknown, now = Date.now()) {
  const r = raw as {
    version: number;
    checked: string;
    quotes: unknown[][];
    sources: string[][];
  };
  const time = Date.parse(r.checked);
  if (
    r.version !== 1 ||
    !Number.isFinite(time) ||
    time > now + 300000 ||
    now - time > 72 * 3600000 ||
    !Array.isArray(r.sources) ||
    !Array.isArray(r.quotes) ||
    r.quotes.length > plans.length ||
    r.sources.length !== expected.size ||
    new Set(r.sources.map((x) => x[0])).size !== expected.size ||
    r.sources.some(
      ([url, status]) =>
        !expected.has(url) ||
        !/^(matched|rendered|new|changed|unavailable|redirect|oversize|manual|HTTP [0-9]{3})$/.test(
          status,
        ),
    )
  )
    throw Error("Invalid source report");
  const updated = new Map<number, number>();
  for (const [market, name, gb, mins, days, price, label] of r.quotes) {
    const ids = plans.flatMap((p, i) =>
      p.c === market &&
      p.brand === name &&
      p.gb === gb &&
      p.minutes === mins &&
      p.days === days &&
      (label === undefined || p.name === label)
        ? [i]
        : [],
    );
    const id = ids[0],
      plan = plans[id];
    if (
      ids.length !== 1 ||
      updated.has(id) ||
      typeof price !== "number" ||
      !Number.isFinite(price) ||
      price < plan.price * 0.5 ||
      price > plan.price * 1.5 ||
      ![
        "Ooredoo|OMN",
        "Virgin Mobile|ARE",
        "Virgin Mobile|KWT",
        "Jawwy|SAU",
        "Mobily|SAU",
        "FRiENDi|OMN",
        "Vodafone|OMN",
        "Virgin Mobile|SAU",
        "Salam Mobile|SAU",
        "Ooredoo|KWT",
        "Ooredoo|QAT",
        "Omantel|OMN",
        "Lebara|SAU",
        "Batelco|BHR",
        "FRiENDi|SAU",
        "Yaqoot|SAU",
        "Vodafone|QAT",
        "du|ARE",
      ].includes(plan.brand + "|" + plan.c) ||
      !r.sources.some(
        ([u, s]) =>
          u === plan.url.split("#")[0] &&
          (u.endsWith(".pdf")
            ? s === "matched"
            : ["matched", "changed", "new", "rendered"].includes(s)),
      )
    )
      throw Error("Invalid price");
    updated.set(id, price);
  }
  return {
    checked: new Date(time).toISOString(),
    sources: r.sources,
    count: updated.size,
    extracted: new Set(updated.keys()),
    offers: plans.map((p, i) => {
      const price = updated.get(i);
      return price === undefined
        ? p
        : {
            ...p,
            price,
            detail:
              p.detail +
              (p.url.includes(".pdf#") ? " · PDF " : " · Web ") +
              new Date(time).toISOString().slice(0, 10),
            annual: price * (p.days ? Math.ceil(365 / p.days) : 12),
          };
    }),
  };
}
