const fs = require("node:fs"),
  crypto = require("node:crypto");
const manifest = JSON.parse(fs.readFileSync("out/artifacts.json"));
if (
  manifest.version !== "10.0.0" ||
  manifest.inputs.length < 20 ||
  manifest.artifacts.length < 10 ||
  manifest.freshness.length !== 6
)
  throw Error("Incomplete inventory");
for (const [dir, items] of [
  ["lib", manifest.inputs],
  ["out", manifest.artifacts],
])
  for (const item of items) {
    const b = fs.readFileSync(dir + "/" + item.file);
    if (
      b.length !== item.bytes ||
      crypto.createHash("sha256").update(b).digest("hex") !== item.sha256
    )
      throw Error(item.file);
  }
const review = manifest.freshness.filter((x) => x.status === "review");
if (review.length) console.warn("Review vintage", review);
console.log(manifest.inputs.length, manifest.artifacts.length);
