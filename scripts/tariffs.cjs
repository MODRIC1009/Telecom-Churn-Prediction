const { createHash } = require("node:crypto");
const fs = require("node:fs");
const { plans } = require("../.tmp/quotes/plans.js");
const { passList } = require("../.tmp/quotes/passes.js");
const unique = [
  ...new Set([...plans, ...passList].map((p) => p.url.split("#")[0])),
].sort();
const clean = (html) =>
  html
    .replace(/<!--[\s\S]*?-->/g, " ")
    .replace(/<(script|style|noscript)\b[^>]*>[\s\S]*?<\/\1>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;|&#160;/g, " ")
    .replace(/\s+/g, " ");
function prices(url, s) {
  const data = [];
  if (url.includes("ooredoo.om/") && s.includes("inclusive of 5% VAT")) {
    for (const m of s.matchAll(
      /(\d+(?:\.\d+)?) (GB|MB) (Daily|Weekly|4 Weeks|12 Weeks)\s*(?:\(NEW\)|\*Available through USSD only)?\s*OMR (\d+(?:\.\d+)?) Buy Now/g,
    )) {
      data.push([
        +m[1] / (m[2] === "MB" ? 1000 : 1),
        0,
        { Daily: 1, Weekly: 7, "4 Weeks": 28, "12 Weeks": 84 }[m[3]],
        +m[4],
      ]);
    }
  } else if (url.includes("virginmobile.ae/")) {
    for (const m of s.matchAll(
      /7 days Data 3GB per day Local 30 min\/SMS Intl\. 20 min\/SMS AED (\d+(?:\.\d+)?) /g,
    ))
      data.push([21, 30, 7, +m[1]]);
  } else if (url.includes("virginmobile.com.kw/")) {
    for (const m of s.matchAll(
      /Social Media Plan (\d+(?:\.\d+)?) KD 110 Gb Data 550 min National/gi,
    ))
      data.push([110, 550, 0, +m[1]]);
  } else if (url.includes("jawwy.sa/")) {
    for (const m of s.matchAll(
      /Jawwy 70 Basic [^\d]{0,6}(\d+(?:\.\d+)?) Inc\. 15% VAT 10 GB data \| 500 national minutes/gi,
    ))
      data.push([10, 500, 30, +m[1]]);
  } else if (url.includes("mobily.com.sa/") && url.endsWith("data-bundles")) {
    for (const m of s.matchAll(
      /\b(\d+)(MB|GB)(?: \+ \d+GB SM)? (\d+) Days SAR (\d+(?:\.\d+)?) \d+ (?:\d+|N\/A)/g,
    ))
      data.push([+m[1] / (m[2] === "MB" ? 1000 : 1), 0, +m[3], +m[4]]);
  } else if (url.endsWith("/voice-prepaid-plans")) {
    for (const m of s.matchAll(
      /Minutes (Unlimited|\d+) Data (\d+)(?:\+\d+)? GB Social Media (?:Unlimited|\d+(?:\+\d+)? GB) (\d+(?:\.\d+)?) SAR \/(4 week|28day|week)\b/g,
    ))
      data.push([
        +m[2],
        m[1] === "Unlimited" ? -1 : +m[1],
        m[4] === "week" ? 7 : 28,
        +m[3],
      ]);
  } else if (url === "https://friendi.om/en/") {
    for (const m of s.matchAll(
      /(\d+\.\d+) Valid for 28 days (\*\d+\*\d+#) .{0,500}?Dial \2 (\d+) GB Data(?: (\d+) min (?:Flexi|Local))?(?= \d+\.\d+ Valid| [A-Za-z]|$)/g,
    ))
      data.push([+m[3], +(m[4] || 0), 28, +m[1]]);
  } else if (url.includes("friendi.om/en/plans/")) {
    for (const m of s.matchAll(
      /(\d+\.\d+) Valid for 28 days (\d+) GB Data Plan Details/g,
    ))
      data.push([+m[2], 0, 28, +m[1]]);
  } else if (url.includes("vodafone.om/plans/prepaid")) {
    for (const m of s.matchAll(
      /RED \d+ (\d+(?:\.\d+)?) \/ 28 Days.{0,80}? (\d+) GB Local Data Enjoy browsing, closer connections, and more streaming\. (?:\d+ Flexi & (\d+) Local Minutes|Unlimited Local Calls)/gi,
    ))
      data.push([+m[2], m[3] ? +m[3] : -1, 28, +m[1]]);
  } else if (url.includes("virginmobile.sa/en/social-media-offers")) {
    for (const m of s.matchAll(
      /Validity (\d+(?:\.\d+)?) SAR (\d+)(?:\+\d+)? GB (\d+)(?:\+\d+)? Min Unlimited 30 Days/g,
    ))
      data.push([+m[2], +m[3], 30, +m[1]]);
  } else if (url.includes("salammobile.sa/en/solo-prepaid")) {
    for (const m of s.matchAll(
      /Solo 149 Prepaid Plan Plan Details Data 59 GB Social Media Unlimited SMS Unlimited Local Minutes Unlimited .{0,135}? (\d+(?:\.\d+)?)SAR \/ 30 days VAT inclusive/g,
    ))
      data.push([59, -1, 30, +m[1]]);
  } else if (url.includes("ooredoo.com.kw/portal/ar/")) {
    for (const m of s.matchAll(
      /ANA Basic 100GB انترنت 5G دقائق اوريدو غير محدودة 100 دقيقة محلية صالحة لمدة 30 يوم (\d+(?:\.\d+)?) د\.ك \/ 30 يوم/g,
    ))
      data.push([100, 100, 30, +m[1], "ANA Basic"]);
    for (const m of s.matchAll(
      /ANA (All In One|Cyber Offer) (\d+)GB انترنت 5G (\d+) دقيقة محلية دقائق Ooredoo غير محدودة 2 د\.ك مكالمات دولية (\d+(?:\.\d+)?) د\.ك \/ 30 يوم/g,
    ))
      data.push([
        +m[2],
        +m[3],
        30,
        +m[4],
        m[1] === "All In One" ? "ANA All in One" : "ANA Cyber Offer",
      ]);
    for (const m of s.matchAll(
      /ANA (?:Boost|Elite) (\d+)(GB|TB) انترنت 5G دقائق اوريدو غير محدودة (\d+) دقيقة محلية صالحة لمدة 30 يوم (\d+(?:\.\d+)?) د\.ك \/ 30 يوم/g,
    ))
      data.push([+m[1] * (m[2] === "TB" ? 1000 : 1), +m[3], 30, +m[4]]);
    for (const m of s.matchAll(
      /ANA Full Force 5G 1TB انترنت دقائق محلية غير محدودة .{0,95}? (\d+(?:\.\d+)?) د\.ك \/ 30 يوم/g,
    ))
      data.push([1000, -1, 30, +m[1]]);
  } else if (url.includes("lebara.sa/en/bundle_category/")) {
    for (const m of s.matchAll(
      /SAR (\d+(?:\.\d+)?) \(incl\. VAT\) [^\s]+ Local Calls (\d+) Mins Data (\d+(?:\.\d+)?) (MB|GB) (?:(?!SAR |Valid for ).){0,200}Valid for (\d+) Days/g,
    ))
      data.push([+m[3] / (m[4] === "MB" ? 1000 : 1), +m[2], +m[5], +m[1]]);
  } else if (url.includes("lebara.sa/en/support/")) {
    const table =
      s
        .split("Retail Price (SAR) Price ex. VAT (SAR) ")[1]
        ?.split(" RELATED")[0] || "";
    for (const m of table.matchAll(/(\d+) (\d+) (\d+(?:\.\d+)?) \d+\.\d{2}/g))
      data.push([+m[1], 0, +m[2], +m[3]]);
  } else if (url.includes("virginmobile.sa/ar/friendi")) {
    for (const m of s.matchAll(
      /فليكسي \d+ \d+\.\d+ (\d+\.\d+) (\d+) يوم (\d+) (\d+) /g,
    ))
      data.push([+m[4], +m[3], +m[2], +m[1]]);
  } else if (url.includes("batelco.com/monthly-local-package")) {
    for (const m of s.matchAll(
      /MONTHLY BD(\d+(?:\.\d+)?) Data (\d+)GB .{0,75}?Free local minutes (\d+) minutes .{0,95}?Validity (\d+) days/g,
    ))
      data.push([+m[2], +m[3], +m[4], +m[1]]);
  } else if (url.includes("yaqoot.sa/en")) {
    for (const m of s.matchAll(
      /Voice Package (\d+) Calls(?: & SMS)? (\d+) GB Internet 4 Weeks Validity .{0,48}? (\d+\.\d+) VAT included/g,
    ))
      data.push([+m[2], +m[1], 28, +m[3]]);
  } else if (url.includes("omantel.om/")) {
    for (const m of s.matchAll(
      /Hayyak \d+ Monthly Omani rial (\d+\.\d+) 4 Weeks Data allowance ([\d.]+) GB(?: \+ [\d.]+ GB)? Flexi Minutes\* \/ Wi-Fi Calling (\d+) Flexi Min/g,
    ))
      data.push([+m[2], +m[3], 28, +m[1]]);
    for (const m of s.matchAll(
      /Baqati \d+ Omani rial (\d+\.\d+) 12 months contract Local & GCC Data (\d+) GB Local minutes & Wi-Fi Calling (Unlimited|\d+ Min)/g,
    ))
      data.push([+m[2], m[3] === "Unlimited" ? -1 : parseInt(m[3]), 0, +m[1]]);
  }
  return matching(url, data);
}
function matching(url, data) {
  const out = [];
  for (const p of plans.filter((p) => p.url.split("#")[0] === url)) {
    const hits = data.filter(
      ([gb, m, d, , key]) =>
        gb === p.gb &&
        m === p.minutes &&
        d === p.days &&
        (!key || key === p.name),
    );
    if (
      hits.length === 1 &&
      hits[0][3] >= p.price * 0.5 &&
      hits[0][3] <= p.price * 1.5
    )
      out.push([
        p.c,
        p.brand,
        p.gb,
        p.minutes,
        p.days,
        hits[0][3],
        ...hits[0].slice(4),
      ]);
  }
  return out;
}
function fromPdf(url, buf, digest, baseline) {
  if (baseline[url] !== digest) return [];
  const proc = require("node:child_process").spawnSync(
    process.env.GULF_PYTHON || "python",
    ["-m", "backend.pdf_quotes", new URL(url).hostname],
    { input: buf, timeout: 18000, maxBuffer: 65536, windowsHide: true },
  );
  if (proc.status !== 0) {
    console.warn("PDF extraction skipped", new URL(url).hostname);
    return [];
  }
  return matching(url, JSON.parse(proc.stdout.toString()));
}
async function inspect(url, baseline) {
  try {
    const res = await fetch(url, {
      signal: AbortSignal.timeout(18000),
      headers: {
        "User-Agent":
          "GulfSignal public tariff monitor (+https://github.com/MODRIC1009/Telecom-Churn-Prediction)",
      },
    });
    if (!res.ok) {
      await res.body?.cancel();
      return { url, status: "HTTP " + res.status };
    }
    if (
      new URL(res.url).hostname.replace(/^www\./, "") !==
      new URL(url).hostname.replace(/^www\./, "")
    ) {
      await res.body?.cancel();
      return { url, status: "redirect" };
    }
    const chunks = [];
    let length = 0;
    for await (const chunk of res.body) {
      length += chunk.length;
      if (length > 12000000) return { url, status: "oversize" };
      chunks.push(chunk);
    }
    const buf = Buffer.concat(chunks),
      pdf = buf.subarray(0, 5).toString() === "%PDF-";
    const s = pdf ? "" : clean(buf.toString());
    const tokens = s.match(
      /\d+(?:\.\d+)?\s*(?:GB|MB|days?|weeks?|minutes?|mins?|AED|SAR|OMR|KD|BD|QR)\b|(?:AED|SAR|OMR|KD|BD|QR)\s*\d+(?:\.\d+)?/gi,
    );
    if (!pdf && !tokens) return { url, status: "manual" };
    const digest = createHash("sha256")
      .update(pdf ? buf : tokens.join("|"))
      .digest("hex");
    return {
      url,
      status: pdf ? "pdf" : "html",
      digest,
      quotes: pdf ? fromPdf(url, buf, digest, baseline) : prices(url, s),
    };
  } catch {
    return { url, status: "unavailable" };
  }
}

// Render only approved public plan pages which require JavaScript.
async function renderSources(results) {
  const hosts = new Set([
    "lebara.sa",
    "virginmobile.sa",
    "www.batelco.com",
    "yaqoot.sa",
    "bidbid.omantel.om",
    "www.omantel.om",
  ]);
  const pages = results.filter(
    (r) =>
      hosts.has(new URL(r.url).hostname) &&
      ["manual", "html"].includes(r.status) &&
      !r.quotes?.length &&
      plans.some((p) => p.url === r.url),
  );
  if (!pages.length || process.env.GULF_RENDER !== "1") return;
  const browser = await require("@playwright/test").chromium.launch({
    executablePath: process.env.GULF_CHROMIUM,
  });
  try {
    for (const row of pages) {
      const page = await browser.newPage({ acceptDownloads: false });
      try {
        const resp = await page.goto(row.url, {
          waitUntil: "domcontentloaded",
          timeout: 25000,
        });
        if (
          !resp?.ok() ||
          (new URL(page.url()).origin !== new URL(row.url).origin &&
            !(
              new URL(row.url).hostname === "www.batelco.com" &&
              new URL(page.url()).origin === "https://batelco.com"
            ))
        )
          continue;
        for (let i = 0; i < 10; i++) {
          const body = await page.locator("body").innerText({ timeout: 3000 });
          if (body.length > 300000) break;
          const found = prices(row.url, body.replace(/\s+/g, " "));
          if (found.length) {
            row.quotes = found;
            row.status = "rendered";
            break;
          }
          await page.waitForTimeout(700);
        }
      } catch {
        console.warn("Render skipped", new URL(row.url).hostname);
      } finally {
        await page.close();
      }
    }
  } finally {
    await browser.close();
  }
}

async function run() {
  const queue = unique.slice(),
    results = [];
  async function worker() {
    while (queue.length) {
      results.push(await inspect(queue.shift(), baseline));
    }
  }

  const baseline = fs.existsSync("data/tariff-baseline.json")
    ? JSON.parse(fs.readFileSync("data/tariff-baseline.json"))
    : {};
  await Promise.all(Array.from({ length: 4 }, worker));
  await renderSources(results);
  results.sort((a, b) => a.url.localeCompare(b.url));
  const hashes = {},
    quotes = results.flatMap((r) => r.quotes || []);
  const sources = results.map(({ url, status, digest }) => {
    if (digest) hashes[url] = digest;
    return [
      url,
      status === "rendered"
        ? "rendered"
        : digest
          ? baseline[url] === digest
            ? "matched"
            : baseline[url]
              ? "changed"
              : "new"
          : status,
    ];
  });
  fs.writeFileSync(
    ".tmp/tariff-hashes.json",
    JSON.stringify(hashes, null, 2) + "\n",
  );
  const report = {
    version: 1,
    checked: new Date().toISOString(),
    quotes,
    sources,
  };
  // Reject ambiguous or inconsistent matches before replacing the public feed.
  const validated = require("../.tmp/quotes/feed.js").applyReport(report);
  if (!validated.count)
    throw Error("No extracted offers. Previous report retained.");
  fs.writeFileSync(".tmp/tariffs.json", JSON.stringify(report, null, 2) + "\n");
  const summary = [
    "## Public price checks",
    quotes.length +
      " matched offers across " +
      sources.length +
      " source URLs. A matching signature does not confirm availability.",
    "",
    "| Status | URL |",
    "|---|---|",
    ...sources.map(([u, v]) => "| " + v + " | " + u + " |"),
  ].join("\n");
  if (process.env.GITHUB_STEP_SUMMARY)
    fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, summary + "\n");
  console.log(
    sources.length,
    "sources",
    Object.keys(hashes).length,
    "signatures",
    quotes.length,
    "parsed prices",
    [...new Set(quotes.map((q) => q[1]))],
  );
  console.log(
    sources
      .filter((s) => s[1] !== "matched" && s[1] !== "new")
      .map(([url, v]) => new URL(url).hostname + " " + v),
  );
}
if (require.main === module)
  run().catch((err) => {
    console.error(err);
    process.exitCode = 1;
  });
module.exports = { clean, prices };
