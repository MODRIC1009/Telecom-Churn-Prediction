const fs = require("node:fs");
fs.mkdirSync("out/engine", { recursive: true });
for (const [pkg, files] of Object.entries({
  "@huggingface/transformers": ["transformers.min.js"],
  "onnxruntime-web": [
    "ort-wasm-simd-threaded.asyncify.mjs",
    "ort-wasm-simd-threaded.asyncify.wasm",
  ],
})) {
  for (const f of files)
    fs.copyFileSync("node_modules/" + pkg + "/dist/" + f, "out/engine/" + f);
}
