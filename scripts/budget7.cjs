const fs = require("node:fs");
for (const [dir, max] of [
  ["out/_next/static", 8500000],
  ["out/engine", 115000000],
]) {
  const bytes = fs.readdirSync(dir, { recursive: true }).reduce((sum, f) => {
    const stat = fs.statSync(dir + "/" + f);
    return sum + (stat.isFile() ? stat.size : 0);
  }, 0);
  console.log(dir, bytes, "/", max);
  if (bytes > max) throw Error("Review asset growth");
}
for (const file of ["world7", "siting7", "advanced7", "prices7"])
  JSON.parse(fs.readFileSync("lib/" + file + ".json"));
