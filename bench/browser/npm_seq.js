import { createKirinuki } from "@tgfjt-boxbox/kirinuki";

// The package's segment() over data/SET/frames in the order of data/SET/seq.txt, one instance per video (the id before its
// last "_"). MODEL is "default" or "video" for the package's own weights, or models/MODEL.tflite; one with a
// previous-mask conv (models/MODEL.prev.json) runs with `video: true`, reading its own last output as on a camera.
// Posts the masks of the ids in data/SET/ids.txt as greenscreen_masks.js does, and the time of each segment() call.
const [set, backend = "auto", name] = location.hash.slice(1).split("/");

async function main() {
  const out = { userAgent: navigator.userAgent, set, backend, model: name, previous: false, frames: 0, images: 0, ms: [], errors: [] };
  try {
    const text = async (url) => (await (await fetch(url)).text()).split(/\s+/).filter(Boolean);
    const seq = await text(`../../data/${set}/seq.txt`);
    const keep = new Set(await text(`../../data/${set}/ids.txt`));
    const options = { litertWasmUrl: "/bench/browser/vendor/litertjs/core/wasm/", backend };
    if (name === "video") {
      options.video = out.previous = true;
    } else if (name !== "default") {
      const previousUrl = new URL(`../../models/${name}.prev.json`, location.href).href;
      out.previous = (await fetch(previousUrl, { method: "HEAD" })).ok;
      Object.assign(options, { video: out.previous, previousUrl, modelUrl: new URL(`../../models/${name}.tflite`, location.href).href });
    }
    const canvas = document.createElement("canvas");
    let kirinuki, video;
    for (const id of seq) {
      try {
        const v = id.slice(0, id.lastIndexOf("_"));
        if (v !== video) {
          await kirinuki?.close();
          kirinuki = await createKirinuki(document.createElement("canvas"), options);
          out.backend = kirinuki.backend;
          video = v;
        }
        const img = new Image();
        img.src = `../../data/${set}/frames/${id}.jpg`;
        await img.decode();
        const t0 = performance.now();
        const { width, height, person } = await kirinuki.segment(img);
        out.ms.push(performance.now() - t0);
        out.frames++;
        if (!keep.has(id)) continue;
        Object.assign(canvas, { width, height });
        const ctx = canvas.getContext("2d");
        const data = ctx.createImageData(width, height);
        for (let i = 0; i < person.length; i++) {
          const g = Math.round(Math.min(1, Math.max(0, person[i])) * 255);
          data.data[4 * i] = data.data[4 * i + 1] = data.data[4 * i + 2] = g;
          data.data[4 * i + 3] = 255;
        }
        ctx.putImageData(data, 0, 0);
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
        const posted = await fetch(`/mask/${id}.png`, { method: "POST", body: blob });
        if (!posted.ok) throw new Error(`POST /mask/${id}.png: ${posted.status}`);
        out.images++;
      } catch (e) {
        out.errors.push(`${id}: ${String((e && e.stack) || e)}`);
      }
    }
    await kirinuki?.close();
  } catch (e) {
    out.errors.push(String((e && e.stack) || e));
  }
  await fetch("/result", { method: "POST", body: JSON.stringify(out) });
}

main();
