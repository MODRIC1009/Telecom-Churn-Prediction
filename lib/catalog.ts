export const markets = {
  SAU: [
    "Saudi Arabia",
    "السعودية",
    "SAR",
    "CST",
    "https://www.cst.gov.sa/en/knowledge-center/open-data",
  ],
  ARE: [
    "United Arab Emirates",
    "الإمارات",
    "AED",
    "TDRA",
    "https://tdra.gov.ae/en/open-data/data-sets",
  ],
  KWT: ["Kuwait", "الكويت", "KWD", "CITRA", "https://www.citra.gov.kw/"],
  OMN: ["Oman", "عُمان", "OMR", "TRA", "https://tra.gov.om/"],
  QAT: ["Qatar", "قطر", "QAR", "CRA", "https://www.cra.gov.qa/"],
  BHR: ["Bahrain", "البحرين", "BHD", "TRA", "https://www.tra.org.bh/en/"],
};
export type Code = keyof typeof markets;
export const codes = Object.keys(markets) as Code[];
export const networks: Record<Code, string[][]> = {
  ARE: [
    ["e& UAE", "etisalat.ae"],
    ["du", "du.ae"],
    ["Virgin Mobile", "virginmobile.ae", "Digital"],
    ["swyp", "swyp.ae", "Digital"],
  ],
  SAU: [
    ["stc", "stc.com.sa"],
    ["Mobily", "mobily.com.sa"],
    ["Zain", "sa.zain.com"],
    ["Virgin Mobile", "virginmobile.sa", "Virtual"],
    ["Lebara", "lebara.sa", "Virtual"],
    ["Salam Mobile", "salammobile.sa", "Virtual"],
    ["Jawwy", "jawwy.sa", "Digital"],
    ["Yaqoot", "yaqoot.sa", "Digital"],
    ["FRiENDi", "virginmobile.sa/ar/friendi-flexi-plan-ar/", "Virtual"],
    ["Red Bull MOBILE", "redbullmobile.sa", "Virtual"],
  ],
  KWT: [
    ["Zain", "kw.zain.com"],
    ["Ooredoo", "ooredoo.com.kw"],
    ["stc", "stc.com.kw"],
    ["Virgin Mobile", "virginmobile.com.kw", "Virtual"],
  ],
  QAT: [
    ["Vodafone", "vodafone.qa"],
    ["Ooredoo", "ooredoo.qa"],
  ],
  BHR: [
    ["Batelco", "batelco.com"],
    ["stc", "stc.com.bh"],
    ["Zain", "bh.zain.com"],
  ],
  OMN: [
    ["Omantel", "omantel.om"],
    ["Ooredoo", "ooredoo.om"],
    ["Vodafone", "vodafone.om"],
    ["FRiENDi", "friendi.om/en/", "Virtual"],
    ["Renna", "rennamobile.com", "Virtual"],
  ],
};
export const tariffs: Record<Code, [string, string, string, number[][]]> = {
  ARE: [
    "e& · Monthly Combo",
    "https://prodnew.etisalat.ae/en/c/support/mobile/prepaid/combo-packs/overview-and-benefits.html",
    "Flexi minutes · 5% VAT excluded · monthly",
    [
      [35, 0.5, 15],
      [50, 0.75, 30],
      [100, 1.5, 100],
      [150, 3, 150],
      [200, 5, 200],
    ],
  ],
  OMN: [
    "Omantel · Hayyak",
    "https://www.omantel.om/en/Personal/mobile-prepaid",
    "Flexi minutes · excludes bonus data · 28 days",
    [
      [13, 18, 350],
      [16, 23, 450],
      [21, 40, 650],
    ],
  ],
  KWT: [
    "Zain · eeZee",
    "https://www.kw.zain.com/en/shop/eezee-plans",
    "Local minutes · 30 days",
    [[5, 30, 100]],
  ],
  BHR: [
    "Batelco · Monthly Local",
    "https://www.batelco.com/monthly-local-package",
    "Fair use applies · 30 days",
    [[7.8, 16, 500]],
  ],
  QAT: [
    "Ooredoo · Hala Super",
    "https://www.ooredoo.qa/web/wp-content/uploads/2026/05/C11-01-Prepaid-Mobile-Services-191.pdf#page=11",
    "Base allowances · 28 days",
    [
      [50, 5, 200],
      [65, 8, 240],
      [75, 10, 300],
      [125, 19, 500],
      [250, 30, 1000],
    ],
  ],
  SAU: [
    "stc · Sawa Like Plus",
    "https://www.stc.com.sa/content/stc-public-store/sa/en/public-store-landing-page/postpaid-landing-page/plan-detail.html?productId=SRVPRO1135625&simType=REGULAR&type=new",
    "VAT included · excludes social data · 28 days",
    [[86.25, 20, 600]],
  ],
};
export const commercial: Partial<Record<Code, number[]>> = {
  QAT: [6, 2, 41, 39],
  KWT: [2, 1, 50, 30],
  OMN: [3, 3, 12, 20],
};
export const presentation =
  "https://www.ooredoo.com/wp-content/uploads/2026/02/1.0-presentation-FY-2025_Final.pdf#page=34";
