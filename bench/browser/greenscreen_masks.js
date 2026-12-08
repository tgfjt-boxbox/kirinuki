import { FilesetResolver, ImageSegmenter } from "./vendor/package/vision_bundle.mjs";

const [gt, model, delegate] = location.hash.slice(1).split("/");

function personConfidence(masks) {
  const f = masks[0].getAsFloat32Array();
  return masks.length === 1 ? f : f.map((v) => 1 - v);
}

async function main() {
  const out = { userAgent: navigator.userAgent, gt, model, delegate, images: 0, size: null, errors: [] };
  try {
    if (!gt || !model || !["GPU", "CPU"].includes(delegate)) throw new Error(`bad hash: ${location.hash}`);
    const fileset = await FilesetResolver.forVisionTasks("./vendor/package/wasm");
    const seg = await ImageSegmenter.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: `../../models/${model}.tflite`, delegate },
      runningMode: "IMAGE", outputConfidenceMasks: true, outputCategoryMask: false,
    });
    const index = (await (await fetch(`../../data/${gt}/index.tsv`)).text()).split("\n").slice(1).filter(Boolean);
    const ids = index.map((line) => line.split("\t")[0]);
    const canvas = document.createElement("canvas");
    for (const id of ids) {
      try {
        const img = new Image();
        img.src = `../../data/${gt}/frames/${id}.jpg`;
        await img.decode();
        const res = seg.segment(img);
        const { width, height } = res.confidenceMasks[0];
        const conf = personConfidence(res.confidenceMasks);
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        const data = ctx.createImageData(width, height);
        for (let i = 0; i < conf.length; i++) {
          const v = Math.round(Math.min(1, Math.max(0, conf[i])) * 255);
          data.data[4 * i] = data.data[4 * i + 1] = data.data[4 * i + 2] = v;
          data.data[4 * i + 3] = 255;
        }
        ctx.putImageData(data, 0, 0);
        res.close();
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
        const posted = await fetch(`/mask/${id}.png`, { method: "POST", body: blob });
        if (!posted.ok) throw new Error(`POST /mask/${id}.png: ${posted.status}`);
        out.images++;
        out.size = [width, height];
      } catch (e) {
        out.errors.push(`${id}: ${String((e && e.stack) || e)}`);
      }
    }
    seg.close();
  } catch (e) {
    out.errors.push(String((e && e.stack) || e));
  }
  await fetch("/result", { method: "POST", body: JSON.stringify(out) });
}

main();
