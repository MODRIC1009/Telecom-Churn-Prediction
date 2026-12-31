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
