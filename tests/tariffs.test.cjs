const { test } = require("node:test");
const assert = require("node:assert/strict");
const { clean, prices } = require("../scripts/tariffs.cjs");
const { plans } = require("../.tmp/quotes/plans.js");

test("Hala requires visible, unambiguous and bounded price data", () => {
  const url = plans.find((p) => p.c === "OMN" && p.brand === "Ooredoo").url;
  const offer = "3 GB 4 Weeks OMR 3.5 Buy Now";
  const parse = (text) => prices(url, clean("inclusive of 5% VAT " + text));
  assert.deepEqual(parse(offer), [["OMN", "Ooredoo", 3, 0, 28, 3.5]]);
  for (const invalid of [
    "<!--" + offer + "-->",
    "<script>" + offer + "</script>",
    offer + " " + offer,
    offer.replace("3.5", "50"),
    offer.replace("4 Weeks", "3 Weeks"),
  ]) {
    assert.deepEqual(parse(invalid), []);
  }
});

test("UAE visitor data requires the published daily cap and minutes", () => {
  const url = plans.find(
    (p) => p.c === "ARE" && p.brand === "Virgin Mobile",
  ).url;
  const offer =
    "7 days Data 3GB per day Local 30 min/SMS Intl. 20 min/SMS AED 142.86 Get plan";
  assert.deepEqual(prices(url, offer), [
    ["ARE", "Virgin Mobile", 21, 30, 7, 142.86],
  ]);
  assert.deepEqual(prices(url, offer.replace("3GB", "2GB")), []);
});

test("base data excludes bonuses and repeated rows are withheld", () => {
  const url = plans.find((p) => p.brand === "Mobily" && p.gb === 36).url;
  const offer = "36GB + 36GB SM 30 Days SAR 109.25 7050 7052";
  assert.deepEqual(prices(url, offer), [["SAU", "Mobily", 36, 0, 30, 109.25]]);
  assert.deepEqual(prices(url, offer + " " + offer), []);
  const voice = plans.find((p) => p.brand === "Mobily" && p.minutes === -1).url;
  assert.deepEqual(
    prices(
      voice,
      "Minutes Unlimited Data 100 GB Social Media Unlimited 220 SAR /4 week",
    ),
    [["SAU", "Mobily", 100, -1, 28, 220]],
  );
});
test("FRiENDi pairs rates only with a matching activation code", () => {
  const url = "https://friendi.om/en/";
  const example =
    "5.000 Valid for 28 days *303*12# content Dial *303*12# 7 GB Data 150 min Local";
  assert.deepEqual(prices(url, example), [["OMN", "FRiENDi", 7, 150, 28, 5]]);
  assert.deepEqual(prices(url, example.replace("Dial *303", "Dial *304")), []);
});

test("browser extraction separates VAT, roaming, bonus and local data", () => {
  const yalla = plans.find(
    (p) => p.brand === "Lebara" && p.minutes === 1000,
  ).url;
  assert.deepEqual(
    prices(
      yalla,
      "SAR 172.50 (incl. VAT) ₠150 Local Calls 1000 Mins Data 70 GB Social Media Unlimited GB Data Roaming in GCC 1 GB Valid for 30 Days",
    ),
    [["SAU", "Lebara", 70, 1000, 30, 172.5]],
  );
  const hayyak = plans.find((p) => p.brand === "Omantel" && p.gb === 18).url;
  assert.deepEqual(
    prices(
      hayyak,
      "Hayyak 13 Monthly Omani rial 13.000 4 Weeks Data allowance 18 GB + 6 GB Flexi Minutes* / Wi-Fi Calling 350 Flexi Min",
    ),
    [["OMN", "Omantel", 18, 350, 28, 13]],
  );
});
