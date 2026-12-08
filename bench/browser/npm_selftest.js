import { createKirinuki } from "@tgfjt-boxbox/kirinuki";
import { loadAndCompile, Environment } from "./vendor/litertjs/core/dist/index.js";
import { areaResize } from "./litert_core.js";
import { gpuHandZoomSegmenter, handBoxes } from "./litert_gpu.js";
import { compositor } from "./compositor.js";
import { FilesetResolver, HandLandmarker } from "./vendor/package/vision_bundle.mjs";

const MODEL = "selfie_multiclass_256x256";
// Three hand searches with detectEvery 3: frames 0, 3 and 6 search, the rest reuse the boxes.
const FRAMES = 7;
const LOCAL = {
  modelUrl: `/models/${MODEL}.tflite`,
  handModelUrl: "/models/hand_landmarker.task",
  litertWasmUrl: "/bench/browser/vendor/litertjs/core/wasm/",
  tasksVisionWasmUrl: "/bench/browser/vendor/package/wasm",
};

const pixels = (gl) => {
  const px = new Uint8Array(gl.drawingBufferWidth * gl.drawingBufferHeight * 4);
  gl.readPixels(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight, gl.RGBA, gl.UNSIGNED_BYTE, px);
  return px;
};

// The demo.js wiring, minus the camera.
async function reference(canvas, width, height) {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice({ requiredFeatures: [...adapter.features].filter((f) => f === "shader-f16") });
  const environment = await Environment.create({ webGpuDevice: device });
  const model = await loadAndCompile(LOCAL.modelUrl, { accelerator: "webgpu", environment });
  const fileset = await FilesetResolver.forVisionTasks(LOCAL.tasksVisionWasmUrl);
  const landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: LOCAL.handModelUrl, delegate: "GPU" }, runningMode: "VIDEO", numHands: 2,
  });
  const frame = Object.assign(document.createElement("canvas"), { width, height });
  const ctx = frame.getContext("2d");
  Object.assign(canvas, { width, height });
  const gl = canvas.getContext("webgl2");
  const composite = compositor(gl);
  const findBoxes = (source) => handBoxes(landmarker.detectForVideo(source, performance.now()).landmarks, width, height, 6);
  const segment = gpuHandZoomSegmenter(device, model, environment, findBoxes, { area: areaResize(MODEL), detectEvery: 3 });
  return async (image) => {
    ctx.drawImage(image, 0, 0, width, height);
    const bg = await segment(frame);
    composite(frame, bg);
    return { bg, px: pixels(gl) };
  };
}

async function run() {
  const image = new Image();
  image.src = "/bench/materials/public/office-peace.png";
  await image.decode();
  const pkgCanvas = document.getElementById("pkg");
  const kirinuki = await createKirinuki(pkgCanvas, LOCAL);
  const ref = await reference(document.getElementById("ref"), image.naturalWidth, image.naturalHeight);
  const gl = pkgCanvas.getContext("webgl2");

  let maxAbsDiff = 0, differingPixels = 0, hands = Infinity, boxesMatch = true, a, b;
  for (let i = 0; i < FRAMES; i++) {
    const got = await kirinuki.draw(image);
    // Read before the next await: without preserveDrawingBuffer the browser may clear the canvas once it presents it.
    a = pixels(gl);
    b = await ref(image);
    hands = Math.min(hands, got.hands.length);
    boxesMatch &&= JSON.stringify(got.hands.map((h) => h.box)) === JSON.stringify(b.bg.hands.map((h) => h.box));
    for (let p = 0; p < a.length; p += 4) {
      let d = 0;
      for (let c = 0; c < 4; c++) d = Math.max(d, Math.abs(a[p + c] - b.px[p + c]));
      maxAbsDiff = Math.max(maxAbsDiff, d);
      differingPixels += d > 0;
    }
  }
  const seen = new Set();
  for (let p = 0; p < a.length; p += 4) seen.add((a[p] << 16) | (a[p + 1] << 8) | a[p + 2]);
  kirinuki.close();
  return { frames: FRAMES, size: [pkgCanvas.width, pkgCanvas.height], max_abs_diff: maxAbsDiff, differing_pixels: differingPixels,
    hands, boxes_match: boxesMatch, distinct_colors: seen.size };
}

async function report(result) {
  document.body.append("RESULT " + JSON.stringify(result));
  await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(result) }).catch(() => {});
}

run().then((r) => report({ ...r, error: null }), (e) => report({ error: String(e && e.stack || e) }));
