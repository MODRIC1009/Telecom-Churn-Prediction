const http = require("node:http"),
  fs = require("node:fs"),
  path = require("node:path");
const prefix =
  process.env.GULF_PAGES === "1" ? "/Telecom-Churn-Prediction" : "";
const base = path.resolve(__dirname, prefix ? "../.tmp/pages" : "../out");
const types = {
  ".css": "text/css",
  ".js": "application/javascript",
  ".html": "text/html",
  ".woff2": "font/woff2",
  ".json": "application/json",
  ".txt": "text/plain",
};
http
  .createServer((req, res) => {
    const url = req.url.split("?")[0].slice(prefix.length);
    const file = path.resolve(base, "." + (url === "/" ? "/index.html" : url));
    if (
      !file.startsWith(base + path.sep) ||
      !Object.hasOwn(types, path.extname(file))
    ) {
      res.writeHead(404).end();
      return;
    }
    fs.readFile(file, (err, data) => {
      if (err) res.writeHead(404).end();
      else
        res
          .writeHead(200, { "Content-Type": types[path.extname(file)] })
          .end(data);
    });
  })
  .listen(prefix ? 4184 : 4183, "127.0.0.1", () =>
    console.log("GulfSignal http://127.0.0.1:4183"),
  );
