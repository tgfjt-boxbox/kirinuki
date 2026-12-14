import { FilesetResolver, ImageSegmenter } from "./vendor/package/vision_bundle.mjs";

// The package's kirinuki.tflite in MediaPipe's ImageSegmenter in VIDEO mode, as an app that runs selfie_segmenter would
// swap it in (MODEL "selfie_segmenter" runs models/selfie_segmenter.tflite the same way, to compare): frames of data/SET/frames in the order of data/SET/seq.txt, masks of the ids in data/SET/ids.txt posted at
// the model's size, and the time of each segmentForVideo() call.
const [set, delegate = "GPU", model = "kirinuki"] = location.hash.slice(1).split("/");
const MODELS = { kirinuki: "../../npm/kirinuki.tflite", selfie_segmenter: "../../models/selfie_segmenter.tflite" };

async function main() {
  const out = { userAgent: navigator.userAgent, set, delegate, model, frames: 0, images: 0, size: null, ms: [], errors: [] };
  try {
    const text = async (url) => {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
      return (await res.text()).split(/\s+/).filter(Boolean);
    };
    const seq = await text(`../../data/${set}/seq.txt`);
    const keep = new Set(await text(`../../data/${set}/ids.txt`));
    const fileset = await FilesetResolver.forVisionTasks("./vendor/package/wasm");
    const segmenter = await ImageSegmenter.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODELS[model], delegate },
      runningMode: "VIDEO", outputConfidenceMasks: true, outputCategoryMask: false,
    });
    const canvas = document.createElement("canvas");
    let timestamp = 0;
    for (const id of seq) {
      try {
        const img = new Image();
        img.src = `../../data/${set}/frames/${id}.jpg`;
        await img.decode();
        timestamp += 1000 / 24;
        const t0 = performance.now();
        const result = segmenter.segmentForVideo(img, timestamp);
        const person = result.confidenceMasks[0].getAsFloat32Array();
        out.ms.push(performance.now() - t0);
        out.frames++;
        if (keep.has(id)) {
          const { width, height } = result.confidenceMasks[0];
          Object.assign(canvas, { width, height });
          const ctx = canvas.getContext("2d");
          const data = ctx.createImageData(width, height);
          for (let i = 0; i < person.length; i++) {
            data.data[4 * i] = data.data[4 * i + 1] = data.data[4 * i + 2] = Math.round(Math.min(1, Math.max(0, person[i])) * 255);
            data.data[4 * i + 3] = 255;
          }
          ctx.putImageData(data, 0, 0);
          const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
          const posted = await fetch(`/mask/${id}.png`, { method: "POST", body: blob });
          if (!posted.ok) throw new Error(`POST /mask/${id}.png: ${posted.status}`);
          out.images++;
          out.size = [width, height];
        }
        result.close();
      } catch (e) {
        out.errors.push(`${id}: ${String((e && e.stack) || e)}`);
      }
    }
    segmenter.close();
  } catch (e) {
    out.errors.push(String((e && e.stack) || e));
  }
  await fetch("/result", { method: "POST", body: JSON.stringify(out) });
}

main();
