const fs = require("node:fs"),
  crypto = require("node:crypto");
const files = [
  "/",
  "/site.webmanifest",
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
  .digest("hex")
  .slice(0, 16);
fs.writeFileSync(
  "out/sw.js",
  `const id="gs-${id}",files=${JSON.stringify(files)};
self.addEventListener("install",e=>e.waitUntil(caches.open(id).then(c=>c.addAll(files)).then(()=>self.skipWaiting())))
self.addEventListener("activate",e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith("gs-")&&k!==id).map(k=>caches.delete(k)))).then(()=>self.clients.claim())))
self.addEventListener("fetch",e=>{
 const u=new URL(e.request.url)
 if(e.request.method!=="GET"||u.origin!==location.origin||!files.includes(u.pathname))return
 e.respondWith((async()=>{const c=await caches.open(id);
 if(u.pathname==="/"){try{return await fetch(e.request)}catch{return await c.match("/")}}
 return await c.match(u.pathname)||fetch(e.request)})())
})`,
);
