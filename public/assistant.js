import {
  pipeline,
  env,
  LogitsProcessorList,
} from "/engine/transformers.min.js";
env.allowLocalModels = false;
env.useBrowserCache = true;
// Stream large model files into origin-private storage. Writes become visible on close.
if (navigator.storage?.getDirectory) {
  const file = async (key, create) => {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle("gulfsignal-ai", { create });
    const hash = await crypto.subtle.digest(
      "SHA-256",
      new TextEncoder().encode(key),
    );
    const name = Array.from(new Uint8Array(hash), (x) =>
      x.toString(16).padStart(2, "0"),
    ).join("");
    return dir.getFileHandle(name, { create });
  };
  env.useBrowserCache = false;
  env.useCustomCache = true;
  env.customCache = {
    async match(key) {
      try {
        const item = await (await file(key, false)).getFile();
        if (item.size)
          return new Response(item, {
            headers: { "content-length": String(item.size) },
          });
      } catch {}
    },
    async put(key, response) {
      try {
        const stream = await (await file(key, true)).createWritable();
        await response.body.pipeTo(stream);
      } catch {
        postMessage({ storage: false });
      }
    },
  };
}
env.backends.onnx.wasm.numThreads = 1;
const base = location.origin + "/engine/ort-wasm-simd-threaded.asyncify.";
env.backends.onnx.wasm.wasmPaths = { mjs: base + "mjs", wasm: base + "wasm" };
let bot, embed;
self.onmessage = async ({ data }) => {
  try {
    if (data.search) {
      embed ??= await pipeline(
        "feature-extraction",
        "Xenova/all-MiniLM-L6-v2",
        {
          revision: "751bff37182d3f1213fa05d7196b954e230abad9",
          device: "wasm",
          dtype: "q8",
        },
      );
      const [query, ...passages] = (
        await embed(data.search, { pooling: "mean", normalize: true })
      ).tolist();
      postMessage({
        matches: passages
          .map((v, i) => ({
            i,
            score: v.reduce((n, x, j) => n + x * query[j], 0),
          }))
          .sort((a, b) => b.score - a.score)
          .slice(0, 3),
      });
      return;
    }
    bot ??= await pipeline(
      "text-generation",
      data.large
        ? "onnx-community/Qwen2.5-1.5B-Instruct"
        : "onnx-community/Qwen2.5-0.5B-Instruct",
      {
        device: "wasm",
        dtype: "int8",
        revision: data.large
          ? "d54957e3af1be04546436e874a60fe386041b244"
          : "22942cb7d7ba4cc81bb4673549ca4d4614469b5e",
        progress_callback: (e) => {
          if (e.status === "progress" && e.file.endsWith(".onnx"))
            postMessage({ progress: Math.round(e.progress) });
        },
      },
    );
    postMessage({ progress: 100 });
    const allowed = Array.from(
      { length: data.facts.split("\n").length - 1 },
      (_, i) =>
        Number(
          bot.tokenizer.encode(String(i + 1), { add_special_tokens: false })[0],
        ),
    ).slice(0, 6);
    const mask = new LogitsProcessorList();
    mask.push((_, logits) => {
      const values = allowed.map((id) => logits.data[id]);
      logits.data.fill(-Infinity);
      allowed.forEach((id, i) => (logits.data[id] = values[i]));
      return logits;
    });
    const result = await bot(
      [
        {
          role: "system",
          content:
            "Choose which numbered fact best answers the question. Respond with the fact number only, one digit. Do not write words.",
        },
        { role: "user", content: data.facts },
      ],
      {
        max_new_tokens: 1,
        logits_processor: mask,
        do_sample: false,
        return_full_text: false,
      },
    );
    const v = result[0].generated_text;
    postMessage({ answer: typeof v === "string" ? v : v.at(-1).content });
  } catch (e) {
    postMessage({ error: String(e) });
  }
};
