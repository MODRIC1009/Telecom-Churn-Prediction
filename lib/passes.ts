import type { Code } from "./catalog";
export const passList: {
  c: Code;
  name: string;
  url: string;
  items: [number, number, number | null][];
}[] = [
  {
    c: "ARE",
    name: "swyp · Daily data",
    url: "https://www.swyp.ae/Indy/website/en/",
    items: [[24, 35, 0.5]],
  },
  {
    c: "ARE",
    name: "swyp · Daily combo",
    url: "https://www.swyp.ae/Indy/website/en/",
    items: [[24, 60, 1]],
  },
  {
    c: "QAT",
    name: "Vodafone · GCC Passport",
    url: "https://www.vodafone.qa/en/about-us/media/document/1551519576682/260108-tariff-notification-prepaid-v1.pdf#page=16",
    items: [[168, 150, 10]],
  },
  {
    c: "BHR",
    name: "stc · Global (GCC fair use)",
    url: "https://www.stc.com.bh/mobile/prepaid-roaming",
    items: [
      [168, 16.5, 1],
      [360, 27.5, 2],
      [720, 44, 5],
    ],
  },
  {
    c: "KWT",
    name: "stc · Internet Roam (2 GB/day)",
    url: "https://www.stc.com.kw/stckw/en/service?addonFlow=postpaid&id=637db9a5134d74b31c0e5387",
    items: [[168, 7, 14]],
  },
  {
    c: "OMN",
    name: "Omantel · Jawazak",
    url: "https://www.omantel.om/en/personal/roaming/jawazak-gcc",
    items: [
      [72, 2.1, 2],
      [168, 4.2, 5],
    ],
  },
  {
    c: "SAU",
    name: "Mobily · GCC",
    url: "https://mobily.com.sa/wps/portal/web/personal/services/details/roaming-and-international/roaming-abroad/gcc-roaming-calls-internet-bundles",
    items: [
      [12, 79.35, null],
      [72, 217.35, null],
      [168, 343.85, null],
      [240, 458.85, null],
    ],
  },
  {
    c: "SAU",
    name: "stc · GCC",
    url: "https://www.stc.com.sa/en/personal/mobile/roaming/roaming-packages.html",
    items: [
      [48, 172.5, null],
      [96, 287.5, null],
      [240, 460, null],
    ],
  },
];
