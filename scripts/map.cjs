const fs = require("node:fs"),
  world = require("world-atlas/countries-50m.json"),
  { feature } = require("topojson-client");
const names = {
  682: "SAU",
  784: "ARE",
  634: "QAT",
  414: "KWT",
  48: "BHR",
  512: "OMN",
};
const result = {};
for (const f of feature(world, world.objects.countries).features) {
  const id = names[+f.id] || f.properties.name;
  let d = "";
  for (const poly of f.geometry.type === "Polygon"
    ? [f.geometry.coordinates]
    : f.geometry.coordinates) {
    const ring = poly[0];
    if (!ring.some(([x, y]) => x > 33 && x < 63 && y > 13 && y < 35)) continue;
    const points = ring.map(
      ([x, y]) => Math.round((x - 33) * 24) + "," + Math.round((34 - y) * 26),
    );
    d += "M" + points.filter((p, i) => p !== points[i - 1]).join(" ") + "Z";
  }
  if (d) result[id] = d;
}
fs.writeFileSync("lib/paths.json", JSON.stringify(result));
