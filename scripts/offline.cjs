const fs = require("node:fs"),
  crypto = require("node:crypto");
const files = [
  "/",
  "/site.webmanifest",
  "/assistant.js",
  "/champion.json",
  "/icon192.png",
  "/icon512.png",
  "/favicon.ico",
  ...fs
    .readdirSync("out/_next/static", { recursive: true })
    .filter((f) => /\.(js|css|woff2)$/.test(f))
    .map((f) => "/_next/static/" + f.replaceAll("\\", "/")),
];
const id = crypto
  .createHash("sha256")
  .update(JSON.stringify(files))
  .update(fs.readFileSync("out/index.html"))
  .update(fs.readFileSync("out/assistant.js"))
  .update(fs.readFileSync("out/engine/transformers.min.js"))
  .update(fs.readFileSync("out/engine/duckdb-browser-eh.worker.js"))
  .digest("hex")
  .slice(0, 16);
fs.writeFileSync(
  "out/sw.js",
  `const id="gs-${id}",files=${JSON.stringify(files)};
self.addEventListener("install",e=>e.waitUntil(caches.open(id).then(c=>c.addAll(files)).then(()=>self.skipWaiting())))
self.addEventListener("activate",e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith("gs-")&&k!==id).map(k=>caches.delete(k)))).then(()=>self.clients.claim())))
self.addEventListener("fetch",e=>{
 if(new URL(e.request.url).origin===location.origin && new URL(e.request.url).pathname.startsWith("/engine/")){
 e.respondWith((async()=>{const c=await caches.open(id);const hit=await c.match(e.request);if(hit)return hit;const res=await fetch(e.request);if(res.ok)await c.put(e.request,res.clone()).catch(()=>{});return res})());return
 }
 const u=new URL(e.request.url)
 if(e.request.method!=="GET"||u.origin!==location.origin||!files.includes(u.pathname))return
 e.respondWith((async()=>{const c=await caches.open(id);
 if(u.pathname==="/"){try{return await fetch(e.request)}catch{return await c.match("/")}}
 return await c.match(u.pathname)||fetch(e.request)})())
})`,
);
