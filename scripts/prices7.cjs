const ExcelJS = require("exceljs"),
  fs = require("node:fs"),
  crypto = require("node:crypto");
const url =
  "https://www.itu.int/en/ITU-D/Statistics/Documents/ICT_Prices/ITU_ICTPriceBaskets_2008-2025.xlsx";
(async () => {
  const path = ".tmp/price7.xlsx";
  if (!fs.existsSync(path)) {
    fs.mkdirSync(".tmp", { recursive: true });
    const res = await fetch(url);
    if (!res.ok) throw Error(String(res.status));
    fs.writeFileSync(path, new Uint8Array(await res.arrayBuffer()));
  }
  const book = new ExcelJS.Workbook();
  await book.xlsx.readFile(path);
  const sheet = book.getWorksheet("economies_2008-2025"),
    col = sheet.getRow(1).values.indexOf(2025);
  if (col < 0) throw Error("Missing 2025");
  const data = Object.fromEntries(
    Object.keys(require("../lib/world7.json").data).map((c) => [
      c,
      [null, null],
    ]),
  );
  sheet.eachRow(({ values: v }) => {
    const i = ["i271mb_5GB_GNI", "i154_FBB5_GNI"].indexOf(v[3]);
    if (Object.hasOwn(data, v[1]) && i >= 0 && typeof v[col] === "number")
      data[v[1]][i] = v[col];
  });
  if (data.ARE[0] !== 0.71) throw Error("Review changed ITU source");
  fs.writeFileSync(
    "lib/prices7.json",
    JSON.stringify({
      url,
      sha: crypto
        .createHash("sha256")
        .update(fs.readFileSync(path))
        .digest("hex"),
      data,
    }) + "\n",
  );
  console.log(Object.values(data).filter((v) => v[0] != null).length);
})();
