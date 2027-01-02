const http = require("node:http"),
  fs = require("node:fs"),
  path = require("node:path");
const base = path.resolve(__dirname, "../out");
const types = {
  ".webmanifest": "application/manifest+json",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".css": "text/css",
  ".mjs": "application/javascript",
  ".wasm": "application/wasm",
  ".js": "application/javascript",
  ".html": "text/html",
  ".woff2": "font/woff2",
  ".json": "application/json",
  ".ipynb": "application/x-ipynb+json",
  ".txt": "text/plain",
};
http
  .createServer((req, res) => {
    const url = req.url.split("?")[0];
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
  .listen(Number(process.env.PORT || 4183), "127.0.0.1", () =>
    console.log("GulfSignal http://127.0.0.1:" + (process.env.PORT || 4183)),
  );
