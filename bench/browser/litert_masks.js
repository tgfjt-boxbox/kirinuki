import { loadLiteRt, loadAndCompile, Environment } from "./vendor/litertjs/core/dist/index.js";
import { SIZE, areaResize, modelKind, preprocess, infer } from "./litert_core.js";
import { gpuSegmenter, gpuZoomSegmenter, gpuHandZoomSegmenter, handBoxes, handZoomedAt, zoomedAt } from "./litert_gpu.js";
import { FilesetResolver, HandLandmarker } from "./vendor/package/vision_bundle.mjs";

const MASK_MAX = 1024;
const HAND_K = 6;
const FEATHER = 8;
// Built per call so that it follows setSize() in litert_core.js
const noPerson = () => new Float32Array(SIZE * SIZE).fill(1);
const [source, list, framing, path = "cpu", modelName = "selfie_multiclass_256x256"] = location.hash.slice(1).split("/");
const SOURCES = {
  hagrid: { list: `../../data/hagrid_v1/${list}.txt`, url: (line) => `../../data/hagrid_v1/${line}` },
  ep: { list: `../../data/easyportrait/${list}.txt`, url: (id) => `../../data/easyportrait/images/${id}.jpg` },
  oi: { list: `../../data/openimages/${list}.txt`, url: (id) => `../../data/openimages/test-images/${id}.jpg` },
  ep_train: { list: `../../data/easyportrait_train/${list}.txt`, url: (id) => `../../data/easyportrait_train/images/${id}.jpg` },
};

function cropBox(w, h) {
  const target = 640 / 480;
  if (w / h > target) {
    const cw = Math.round(h * target);
    return [Math.floor((w - cw) / 2), 0, cw, h];
  }
  const ch = Math.round(w / target);
  return [0, Math.floor((h - ch) / 2), w, ch];
}

async function main() {
  const out = { userAgent: navigator.userAgent, source, list, framing, path, model: modelName, images: 0, errors: [] };
  try {
    if (!SOURCES[source] || !["crop43", "whole"].includes(framing) || !["cpu", "wasm", "gpu", "zoom", "first", "second", "hand"].includes(path)) throw new Error(`bad hash: ${location.hash}`);
    const adapter = await navigator.gpu.requestAdapter();
    const device = await adapter.requestDevice({ requiredFeatures: [...adapter.features].filter((f) => f === "shader-f16") });
    await loadLiteRt("./vendor/litertjs/core/wasm/");
    const environment = await Environment.create({ webGpuDevice: device });
    const model = await loadAndCompile(`../../models/${modelName}.tflite`, { accelerator: path === "wasm" ? "wasm" : "webgpu", environment });
    const kind = modelKind(model);
    out.model_kind = kind.name;
    const lines = (await (await fetch(SOURCES[source].list)).text()).split("\n").map((l) => l.trim()).filter(Boolean);
    const frameCtx = Object.assign(document.createElement("canvas"), { width: 640, height: 480 }).getContext("2d", { willReadFrequently: true });
    const smallCtx = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE }).getContext("2d", { willReadFrequently: true });
    const maskCanvas = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
    const maskCtx = maskCanvas.getContext("2d");
    const host = new Float32Array(SIZE * SIZE * 3);
    const area = areaResize(modelName);
    // "hand" is the hand zoom of litert.html (#158): HandLandmarker in IMAGE mode, since the frames are unrelated photos.
    let detect = null;
    if (path === "hand") {
      const fileset = await FilesetResolver.forVisionTasks("./vendor/package/wasm");
      const landmarker = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "../../models/hand_landmarker.task", delegate: "GPU" }, runningMode: "IMAGE", numHands: 2,
      });
      detect = (source) => handBoxes(landmarker.detect(source).landmarks, source.naturalWidth ?? source.width, source.naturalHeight ?? source.height, HAND_K);
    }
    const segment = path === "hand" ? gpuHandZoomSegmenter(device, model, environment, detect, { area }) : path === "gpu" ? gpuSegmenter(device, model, environment, { area }) : ["zoom", "first", "second"].includes(path) ? gpuZoomSegmenter(device, model, environment, { area }) : async (frame) => {
      preprocess(smallCtx, frame, host, kind);
      return infer(model, environment, host, kind);
    };
    const fullCanvas = document.createElement("canvas");
    const boxes = {};
    for (const line of lines) {
      const stem = line.split("/").pop().replace(/\.[^.]+$/, "");
      try {
        const img = new Image();
        img.src = SOURCES[source].url(line);
        await img.decode();
        let frame = img;
        if (framing === "crop43") {
          const [sx, sy, sw, sh] = cropBox(img.naturalWidth, img.naturalHeight);
          frameCtx.drawImage(img, sx, sy, sw, sh, 0, 0, 640, 480);
          frame = frameCtx.canvas;
        }
        const bg = await segment(frame);
        let target = maskCanvas;
        if (["zoom", "first", "second", "hand"].includes(path)) {
          // The second pass has finer detail than SIZE×SIZE inside the box, so the mask is written at frame resolution
          // (long side capped at MASK_MAX; the evaluators resize it to the image). "first" and "second" write one pass
          // each the same way, to split a difference between the resolution, the first pass, and the second pass.
          if (bg.box) boxes[stem] = bg.box;
          if (bg.hands?.length) boxes[stem] = bg.hands.map((h) => h.box);
          const pass = path === "first" ? { ...bg, box: null } : path === "second" ? { ...bg, first: noPerson() } : bg;
          const fw = frame.naturalWidth ?? frame.width, fh = frame.naturalHeight ?? frame.height;
          const feather = [640 / FEATHER, 640 / FEATHER * fh / fw];
          const at = path === "hand" ? (u, v) => handZoomedAt(pass, u, v, feather) : (u, v) => zoomedAt(pass, u, v);
          const scale = Math.min(1, MASK_MAX / Math.max(fw, fh));
          const w = Math.round(fw * scale), h = Math.round(fh * scale);
          Object.assign(fullCanvas, { width: w, height: h });
          const ctx = fullCanvas.getContext("2d");
          const pixels = ctx.createImageData(w, h);
          for (let y = 0; y < h; y++)
            for (let x = 0; x < w; x++) {
              const v = Math.round((1 - at((x + 0.5) / w, (y + 0.5) / h)) * 255);
              pixels.data.set([v, v, v, 255], (y * w + x) * 4);
            }
          ctx.putImageData(pixels, 0, 0);
          target = fullCanvas;
        } else {
          const pixels = maskCtx.createImageData(SIZE, SIZE);
          for (let i = 0; i < bg.length; i++) {
            const v = Math.round((1 - bg[i]) * 255);
            pixels.data.set([v, v, v, 255], i * 4);
          }
          maskCtx.putImageData(pixels, 0, 0);
        }
        const blob = await new Promise((resolve) => target.toBlob(resolve, "image/png"));
        const res = await fetch(`/mask/${stem}.png`, { method: "POST", body: blob });
        if (!res.ok) throw new Error(`POST mask ${res.status}`);
        out.images++;
      } catch (e) {
        out.errors.push(`${line}: ${e}`);
      }
    }
    out.zoomed = Object.keys(boxes).length;
    out.boxes = boxes;
    model.delete();
  } catch (e) {
    out.error = String(e && e.stack || e);
  }
  await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(out) });
  document.body.append("RESULT " + JSON.stringify({ images: out.images, errors: out.errors.length, error: out.error }));
}
main();
