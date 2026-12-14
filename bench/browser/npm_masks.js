import { createKirinuki } from "@tgfjt-boxbox/kirinuki";

// The package's own segment() on every frame of data/GT, posted as the PNGs greenscreen_masks.js writes, so
// bench/eval_greenscreen.py scores the package and not a copy of its pipeline.
const [gt, backend = "auto", model] = location.hash.slice(1).split("/");

async function main() {
  const out = { userAgent: navigator.userAgent, gt, backend, images: 0, size: null, errors: [] };
  try {
    const index = (await (await fetch(`../../data/${gt}/index.tsv`)).text()).split("\n").slice(1).filter(Boolean);
    const canvas = document.createElement("canvas");
    let kirinuki;
    for (const id of index.map((line) => line.split("\t")[0])) {
      try {
        const img = new Image();
        img.src = `../../data/${gt}/frames/${id}.jpg`;
        await img.decode();
        kirinuki ??= await createKirinuki(document.createElement("canvas"), { litertWasmUrl: "/bench/browser/vendor/litertjs/core/wasm/", backend, ...(model && { modelUrl: `/models/${model}.tflite` }) });
        out.backend = kirinuki.backend;
        const { width, height, person } = await kirinuki.segment(img);
        Object.assign(canvas, { width, height });
        const ctx = canvas.getContext("2d");
        const data = ctx.createImageData(width, height);
        for (let i = 0; i < person.length; i++) {
          const v = Math.round(Math.min(1, Math.max(0, person[i])) * 255);
          data.data[4 * i] = data.data[4 * i + 1] = data.data[4 * i + 2] = v;
          data.data[4 * i + 3] = 255;
        }
        ctx.putImageData(data, 0, 0);
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
        const posted = await fetch(`/mask/${id}.png`, { method: "POST", body: blob });
        if (!posted.ok) throw new Error(`POST /mask/${id}.png: ${posted.status}`);
        out.images++;
        out.size = [width, height];
      } catch (e) {
        out.errors.push(`${id}: ${String((e && e.stack) || e)}`);
      }
    }
    kirinuki?.close();
  } catch (e) {
    out.errors.push(String((e && e.stack) || e));
  }
  await fetch("/result", { method: "POST", body: JSON.stringify(out) });
}

main();
