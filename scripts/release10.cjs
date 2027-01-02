const fs = require("node:fs"),
  crypto = require("node:crypto"),
  path = require("node:path");
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const read = (f) => JSON.parse(fs.readFileSync(f, "utf8"));
const version = read("package.json").version;
const source = read("lib/world7.json"),
  tariffs = read("data/tariff-review.json");
const age = (date) => (Date.now() - Date.parse(date)) / 86400000;
const freshness = [
  ...source.sources.map((s) => ({
    name: s.link.split("/indicator/")[1].split("?")[0],
    date: s.updated,
    days: 400,
  })),
  { name: "tariff checks", date: tariffs.checked, days: 90 },
].map((row) => {
  const days = age(row.date);
  if (!Number.isFinite(days) || days < -1)
    throw Error("Invalid vintage " + row.name);
  return { ...row, status: days > row.days ? "review" : "within window" };
});
if (Object.keys(source.data).length !== 30 || !tariffs.quotes.length)
  throw Error("Empty snapshot");
const pkgs = Object.entries(read("package-lock.json").packages)
  .filter(([p]) => p)
  .map(([p, v]) => ({
    name: p.split("node_modules/").pop(),
    version: v.version,
    license: v.license || "See bundled LICENSE",
    scope: v.dev ? "development" : "runtime",
    folder: p,
  }));
const notices = [];
for (const pkg of pkgs) {
  if (!fs.existsSync(pkg.folder)) continue;
  for (const file of fs
    .readdirSync(pkg.folder)
    .filter((x) => /^(licen[cs]e|notice)(\.(txt|md))?$/i.test(x))) {
    const p = path.join(pkg.folder, file);
    if (fs.statSync(p).isFile())
      notices.push(
        pkg.name +
          "@" +
          pkg.version +
          " / " +
          file +
          "\n" +
          fs.readFileSync(p, "utf8"),
      );
  }
}
fs.writeFileSync(
  "out/dependencies.txt",
  pkgs
    .map((p) => [p.scope, p.name, p.version, p.license].join(" · "))
    .join("\n") +
    "\n\n" +
    notices.join("\n\n"),
);
function list(root, filter) {
  return fs
    .readdirSync(root, { recursive: true })
    .map((x) => x.replaceAll("\\", "/"))
    .filter(filter)
    .sort()
    .flatMap((file) => {
      const p = path.join(root, file);
      if (!fs.statSync(p).isFile()) return [];
      const b = fs.readFileSync(p);
      return [{ file, bytes: b.length, sha256: sha(b) }];
    });
}
const manifest = {
  version,
  algorithm: "SHA-256",
  freshness,
  inputs: list("lib", (x) => x.endsWith(".json")),
  artifacts: list("out", (x) => x !== "artifacts.json"),
};
fs.writeFileSync("out/artifacts.json", JSON.stringify(manifest, null, 2));
console.log(
  "Manifest",
  manifest.artifacts.length,
  "artifacts",
  pkgs.length,
  "locked packages",
  freshness.filter((x) => x.status === "review").length,
  "vintages for review",
);
