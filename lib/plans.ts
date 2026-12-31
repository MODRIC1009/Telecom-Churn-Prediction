import { Code, codes, tariffs } from "./catalog";
type Bundle = [number, number, number, string?];
export type Plan = {
  c: Code;
  brand: string;
  name: string;
  url: string;
  price: number;
  gb: number;
  minutes: number;
  days: number;
  detail: string;
  annual: number;
  visitor: boolean;
};
export const plans: Plan[] = [];
function add(
  c: Code,
  brand: string,
  name: string,
  url: string,
  days: number,
  detail: string,
  rows: Bundle[],
  visitor = false,
) {
  for (const [price, gb, minutes, variant] of rows) {
    plans.push({
      c,
      brand,
      name: variant || name + " " + price,
      url,
      days,
      detail,
      price,
      gb,
      minutes,
      visitor,
      annual: price * (days ? Math.ceil(365 / days) : 12),
    });
  }
}
for (const c of codes) {
  const [title, url, detail, rows] = tariffs[c];
  const [brand, family] = title.split(" · ");
  add(
    c,
    c === "ARE" ? "e& UAE" : brand,
    family,
    url,
    c === "ARE" ? 0 : c === "BHR" || c === "KWT" ? 30 : 28,
    detail,
    rows.map(([p, g, m]) => [
      p,
      g,
      m,
      c === "SAU" || c === "BHR" ? family : undefined,
    ]),
  );
}
add(
  "ARE",
  "du",
  "Tourist",
  "https://www.du.ae/sites/duaediscovery/common/pdfs/du-Tourist-Sim-Manual-Digital-V1.pdf#page=3",
  28,
  "Tourist SIM only",
  [
    [49, 4, 30],
    [99, 10, 60],
  ],
  true,
);
add(
  "OMN",
  "Vodafone",
  "RED",
  "https://www.vodafone.om/plans/prepaid",
  28,
  "Local minutes only",
  [
    [5, 6, 120],
    [7, 8, 150],
    [9, 10, 200],
    [13, 15, 350],
    [17, 20, -1],
    [20, 30, -1],
    [25, 40, -1],
  ],
);
add(
  "BHR",
  "stc",
  "Prepaid",
  "https://www.stc.com.bh/shop/buy-plans/prepaid-plans/orderprepaidvoicesim/156",
  0,
  "VAT included",
  [
    [7.5, 10, 200],
    [8.5, 15, 200, "Flex 8.5"],
    [9.5, 20, 400],
    [11, 30, 500],
  ],
);
add(
  "KWT",
  "Ooredoo",
  "ANA",
  "https://www.ooredoo.com.kw/portal/ar/prepaid_voice",
  30,
  "Online offers",
  [
    [5, 100, 100, "ANA Basic"],
    [6, 300, 300, "ANA Boost"],
    [6, 200, 60, "ANA Cyber Offer"],
    [6, 100, 100, "ANA All in One"],
    [10, 1000, 1000, "ANA Elite"],
    [19, 1000, -1, "ANA Full Force"],
  ],
);
const mobily =
  "https://mobily.com.sa/wps/portal/web/personal/mobily-plans/prepaid-plans/voice-prepaid-plans";
add("SAU", "Mobily", "Prepaid", mobily, 28, "VAT on recharge", [
  [30, 1, 100],
  [75, 10, 500],
  [110, 25, 1500],
  [150, 55, 3000],
  [180, 80, -1],
  [220, 100, -1],
  [150, 70, 1000, "Data Booster 150"],
  [180, 90, 1000, "Data Booster 180"],
  [220, 114, 1000, "Data Booster 220"],
]);
add("SAU", "Mobily", "Weekly", mobily, 7, "VAT on recharge", [[25, 2, 100]]);
for (const [p, g, d] of [
  [10, 1, 3],
  [15, 1.5, 5],
  [20, 2, 7],
  [25, 12, 3],
  [40, 6, 14],
  [50, 8, 28],
  [65, 11, 28],
  [75, 14, 28],
  [80, 12, 28],
  [100, 20, 28],
  [125, 100, 7],
  [150, 25, 28],
  [200, 35, 28],
]) {
  add(
    "QAT",
    "Vodafone",
    "Data",
    "https://www.vodafone.qa/en/about-us/media/document/1551519576682/260108-tariff-notification-prepaid-v1.pdf#page=5",
    d,
    "Data only",
    [[p, g, 0]],
  );
}
export function shortlist(
  c: Code,
  budget: number,
  gb: number,
  minutes: number,
  days: number,
  visitors: boolean,
  catalogue: Plan[] = plans,
) {
  return catalogue
    .filter(
      (p) =>
        p.c === c &&
        (!budget || p.price <= budget) &&
        p.gb >= gb &&
        (p.minutes < 0 || p.minutes >= minutes) &&
        (p.days || 30) >= days &&
        (!p.visitor || visitors),
    )
    .sort((a, b) => a.price - b.price || b.gb - a.gb);
}

for (const [price, gb, days] of [
  [5.75, 0.15, 15],
  [17.25, 0.5, 15],
  [34.5, 1, 30],
  [57.5, 2, 30],
  [86.25, 5, 30],
  [109.25, 36, 30],
  [189.75, 10, 90],
  [155.25, 46, 30],
  [253, 20, 90],
  [241.5, 70, 60],
  [299, 50, 90],
  [184, 100, 30],
  [368, 115, 90],
  [517.5, 300, 90],
  [1035, 600, 180],
])
  add(
    "SAU",
    "Mobily",
    "Data",
    "https://mobily.com.sa/wps/portal/web/personal/mobily-plans/data-bundles",
    days,
    "Data add-on · VAT included",
    [[price, gb, 0]],
  );
add(
  "SAU",
  "stc",
  "Internet",
  "https://www.stc.com.sa/en/personal/mobile/packages/other-services/auto-renewable-packages.html",
  0,
  "Data add-on · VAT included",
  [
    [34.5, 1, 0],
    [109.25, 10, 0],
    [138, 40, 0],
    [184, 100, 0],
  ],
);
add(
  "ARE",
  "e& UAE",
  "Wasel Flexi",
  "https://prodnew.etisalat.ae/en/c/support/mobile/prepaid/wasel-flexi/subscriptions-cancellations.html",
  28,
  "Data add-on · VAT included",
  [
    [31.5, 0.5, 0],
    [52.5, 1, 0],
    [105, 3, 0],
    [157.5, 6, 0],
    [210, 10, 0],
    [315, 20, 0],
    [630, 50, 0],
  ],
);
for (const [price, gb, days] of [
  [10, 4, 2],
  [20, 2, 7],
  [25, 12, 3],
  [40, 6, 14],
  [50, 8, 28],
  [65, 11, 28],
  [75, 14, 28],
  [80, 12, 28],
  [100, 20, 28],
  [150, 25, 28],
  [200, 35, 28],
])
  add(
    "QAT",
    "Ooredoo",
    "Hala Data",
    tariffs.QAT[1].replace("page=11", "page=16"),
    days,
    "Data only",
    [[price, gb, 0]],
  );
add(
  "BHR",
  "stc",
  "Prepaid Broadband",
  "https://www.stc.com.bh/shop/buy-plans/prepaid-plans/orderprepaidvoicesim/156",
  30,
  "Data only",
  [
    [11, 50, 0],
    [9.5, 32, 0],
    [8.5, 20, 0],
  ],
);
add("OMN", "Omantel", "Hayyak", tariffs.OMN[1], 7, "Flexi", [[3, 2.5, 35]]);
add("OMN", "Omantel", "Hayyak", tariffs.OMN[1], 84, "Flexi", [[15, 25, 300]]);
add("QAT", "Ooredoo", "Hala Super", tariffs.QAT[1], 7, "Local minutes", [
  [15, 1.5, 60],
]);
add("QAT", "Ooredoo", "Hala Super", tariffs.QAT[1], 180, "Local minutes", [
  [250, 30, 1000],
]);

add(
  "ARE",
  "du",
  "Power",
  "https://www.du.ae/postpaid?deviceID=Data+Sim",
  0,
  "Postpaid · 12 months · excl. VAT",
  [
    [125, 4, 100],
    [200, 13, 400],
  ],
);
const baqati =
  "https://bidbid.omantel.om/en/personal/mobile-postpaid/plan-new-baqati";
add("OMN", "Omantel", "Baqati", baqati, 0, "Postpaid · verify contract term", [
  [11, 20, 1000],
]);
add("OMN", "Omantel", "Baqati", baqati, 0, "Postpaid · 12 months", [
  [14, 24, -1],
  [18, 30, -1],
  [22, 50, -1],
  [28, 75, -1],
]);

const lebara =
  "https://lebara.sa/en/bundle_category/local-pass/?category=prepaid";
for (const [packageId, price, gb, minutes, days] of [
  [275, 316.25, 100, 2000, 90],
  [220, 253, 120, 700, 30],
  [180, 207, 95, 600, 30],
  [150, 172.5, 70, 1000, 30],
  [130, 149.5, 55, 1000, 30],
  [125, 143.75, 50, 1000, 35],
  [110, 126.5, 40, 1100, 30],
  [99, 113.85, 35, 1000, 30],
  [90, 103.5, 35, 600, 30],
  [70, 80.5, 20, 200, 30],
  [60, 69, 10, 350, 28],
  [55, 63.25, 8, 250, 28],
  [45, 51.75, 5, 200, 21],
  [30, 34.5, 1.5, 150, 30],
  [30, 34.5, 1.5, 100, 28],
  [20, 23, 0.5, 120, 30],
  [10, 11.5, 0.25, 50, 30],
  [55, 63.25, 15, 100, 14],
  [30, 34.5, 3, 200, 14],
  [20, 23, 1.5, 100, 14],
])
  add("SAU", "Lebara", "Yalla", lebara, days, "VAT included", [
    [price, gb, minutes, "Yalla " + packageId + " · " + days + "d"],
  ]);
add(
  "SAU",
  "Virgin Mobile",
  "Social",
  "https://virginmobile.sa/en/social-media-offers/",
  30,
  "Local minutes",
  [
    [150, 10, 1000],
    [215, 100, 5000],
  ],
);
add(
  "SAU",
  "Salam Mobile",
  "Solo",
  "https://salammobile.sa/en/solo-prepaid/?pnoorg=1",
  30,
  "VAT included",
  [[171.35, 59, -1, "Solo 149"]],
);
add(
  "SAU",
  "Zain",
  "Shabab",
  "https://shop.sa.zain.com/en/product/prepaid-voice-shabab-digital/shabab-49",
  28,
  "Local minutes",
  [[49, 2, 100]],
);
const fri = "https://virginmobile.sa/ar/friendi-flexi-plan-ar/";
add("SAU", "FRiENDi", "Flexi", fri, 28, "VAT included", [
  [69, 6, 300, "Flexi 60"],
  [115, 35, 1000, "Flexi 100"],
]);
add("SAU", "FRiENDi", "Flexi", fri, 90, "VAT included", [
  [345, 100, 1500, "Flexi 300"],
]);
add(
  "OMN",
  "Renna",
  "Hero",
  "https://www.rennamobile.com/promos/",
  28,
  "Flexi",
  [[20, 50, 500]],
);
add("OMN", "FRiENDi", "Combo", "https://friendi.om/en/", 28, "VAT included", [
  [10, 18, 180],
  [15, 28, 280],
  [5, 7, 150],
  [8, 14, 300],
  [11, 20, 450],
]);
add("OMN", "FRiENDi", "Data", "https://friendi.om/en/", 28, "Data only", [
  [5, 9, 0],
  [10, 24, 0],
  [15, 36, 0],
  [20, 60, 0],
  [25, 80, 0],
]);

for (const [gb, days, price] of [
  [1, 30, 25],
  [3, 45, 46],
  [5, 45, 65],
  [10, 30, 63],
  [10, 90, 130],
  [25, 45, 100],
  [50, 30, 124],
  [50, 60, 170],
  [50, 90, 200],
  [100, 90, 230],
])
  add(
    "SAU",
    "Lebara",
    "Voucher",
    "https://lebara.sa/en/support/lebara-data-vouchers/?category=prepaid",
    days,
    "Data only",
    [[price, gb, 0]],
  );
add(
  "OMN",
  "FRiENDi",
  "Data",
  "https://friendi.om/en/plans/?bundleType=flexi&planType=combo&source=header%2F",
  28,
  "Data only",
  [[7, 14, 0]],
);

add(
  "ARE",
  "Virgin Mobile",
  "Tourist",
  "https://www.virginmobile.ae/tourist-sim/",
  7,
  "Visitor · 3 GB/day · local minutes or SMS · VAT excluded",
  [[142.86, 21, 30]],
  true,
);
add(
  "SAU",
  "Jawwy",
  "Basic",
  "https://www.jawwy.sa/content/jawwy/en/shop/sim-plans/jawwysim70.html",
  30,
  "VAT included",
  [[80.5, 10, 500, "Jawwy 70 Basic"]],
);
add(
  "SAU",
  "Yaqoot",
  "Voice",
  "https://yaqoot.sa/en",
  28,
  "VAT included · shared call/SMS units except Mini X",
  [
    [67, 7, 400, "Mini X"],
    [90, 30, 300, "1X"],
    [125, 50, 500, "2X"],
    [175, 75, 750, "Voice 75 GB"],
    [220.57, 100, 1000, "Voice 100 GB"],
  ],
);
add(
  "SAU",
  "Red Bull MOBILE",
  "Mazaji",
  "https://redbullmobile.sa/",
  30,
  "VAT excluded · base allowances",
  [
    [130, 55, 1200],
    [120, 50, 1050],
  ],
);
add(
  "KWT",
  "stc",
  "go net",
  "https://www.stc.com.kw/en/helpcenter",
  30,
  "Starter SIM · renewal price unconfirmed",
  [[7, 30, 0]],
);
add(
  "KWT",
  "Virgin Mobile",
  "Social Media",
  "https://www.virginmobile.com.kw/en/",
  0,
  "Monthly cycle assumed · verify validity",
  [[9, 110, 550]],
);
add(
  "BHR",
  "Zain",
  "Super eeZee",
  "https://www.bh.zain.com/Renew-More-%26-Get-More",
  30,
  "Activation allowance · excludes renewal bonuses",
  [[8.5, 12, 500]],
);
const hala =
  "https://www.ooredoo.om/en/personal/mobile/hala-prepaid/hala-add-ons/internet/";
for (const [days, rows] of [
  [
    1,
    [
      [0.1, 0.2, 0],
      [0.04, 0.05, 0],
      [0.5, 0.25, 0],
      [1, 1, 0],
      [1.5, 2, 0],
    ],
  ],
  [
    7,
    [
      [2, 2, 0],
      [4, 5, 0],
    ],
  ],
  [
    28,
    [
      [3, 3, 0],
      [5, 6, 0],
      [10, 15, 0],
      [25, 100, 0],
    ],
  ],
  [84, [[20, 25, 0]]],
] as [number, Bundle[]][])
  add(
    "OMN",
    "Ooredoo",
    "Hala",
    hala,
    days,
    "VAT included · data add-on" + (days === 84 ? " · USSD only" : ""),
    rows,
  );

const vodaCombo =
  "https://www.vodafone.qa/en/about-us/media/document/1551519576682/260108-tariff-notification-prepaid-v1.pdf#page=5";
for (const [price, gb, min, days] of [
  [10, 0.1, 100, 3],
  [15, 1, 60, 10],
  [40, 4, 150, 28],
])
  add(
    "QAT",
    "Vodafone",
    "Combo+",
    vodaCombo,
    days,
    "Base allowances · local minutes",
    [[price, gb, min]],
  );
for (const [price, gb, days, speed] of [
  [125, 100, 7, "1 Mbps"],
  [250, 150, 30, "512 Kbps"],
] as const)
  add(
    "QAT",
    "Ooredoo",
    "Hala Unlimited",
    tariffs.QAT[1].replace("page=11", "page=16"),
    days,
    "Full speed GB · then up to " + speed,
    [[price, gb, 0]],
  );

add(
  "OMN",
  "Omantel",
  "Hayyak",
  tariffs.OMN[1],
  28,
  "Flexi · excludes bonus data",
  [
    [11, 12, 250],
    [8, 8, 150],
    [5, 3.5, 50],
  ],
);
