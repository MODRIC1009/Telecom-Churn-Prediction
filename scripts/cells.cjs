const fs = require("node:fs"),
  { latLngToCell } = require("h3-js");
const mcc = {
  419: "KWT",
  420: "SAU",
  422: "OMN",
  424: "ARE",
  426: "BHR",
  427: "QAT",
};
const data = {};
for (const row of fs
  .readFileSync(".tmp/cells.tsv", "utf8")
  .trim()
  .split("\n")) {
  const [country, network, radio, y, x, count, year] = row.split("\t");
  if (
    !mcc[country] ||
    !["GSM", "UMTS", "LTE", "NR"].includes(radio) ||
    !(+count > 0) ||
    !(+year <= 2021)
  )
    throw Error("Review new source");
  const id = latLngToCell(+y, +x, 6);
  const cell = ((data[mcc[country]] ??= {})[id] ??= {});
  const k = network + "-" + radio;
  cell[k] = (cell[k] || 0) + Number(count);
}
for (const [key, d] of Object.entries(data))
  console.log(
    key,
    Object.keys(d).length,
    Object.values(d)
      .flatMap(Object.values)
      .reduce((a, b) => a + b, 0),
  );
fs.writeFileSync("lib/cells.json", JSON.stringify(data) + "\n");
