import { createKirinuki } from "@tgfjt-boxbox/kirinuki";
import { FilesetResolver, ImageSegmenter } from "./vendor/package/vision_bundle.mjs";

const FRAMES = 60;
const WASM = "/bench/browser/vendor/package/wasm";
const MODEL = new URL("./.npm-build/kirinuki.tflite", import.meta.url).href;
// #cpu or #gpu forces the package's backend; no hash lets it choose.
const BACKEND = location.hash.slice(1) || "auto";

// The same model on its own GPU ImageSegmenter, read back on the CPU: what the package's mask should be. It needs WebGL2.
async function referenceMask(image) {
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  const seg = await ImageSegmenter.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL, delegate: "GPU" },
    canvas: document.createElement("canvas"),
    runningMode: "IMAGE",
    outputConfidenceMasks: true,
    outputCategoryMask: false,
  });
  let person;
  seg.segment(image, (r) => { person = r.confidenceMasks[0].getAsFloat32Array().slice(); });
  seg.close();
  return person;
}

// A 640x480 frame cut from the center of the photo, the size of the camera the demo asks for.
async function cameraFrame() {
  const image = new Image();
  image.src = "/bench/materials/public/office-peace.png";
  await image.decode();
  const [w, h] = [640, 480];
  const frame = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const s = Math.max(w / image.naturalWidth, h / image.naturalHeight);
  const [dw, dh] = [image.naturalWidth * s, image.naturalHeight * s];
  frame.getContext("2d").drawImage(image, (w - dw) / 2, (h - dh) / 2, dw, dh);
  return frame;
}

// Composite pixels top row first, whichever context the package drew with.
function readComposite(canvas, backend) {
  const { width: w, height: h } = canvas;
  if (backend === "cpu") return canvas.getContext("2d").getImageData(0, 0, w, h).data;
  const gl = canvas.getContext("webgl2");
  const flipped = new Uint8Array(w * h * 4), px = new Uint8Array(w * h * 4);
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, flipped);
  for (let y = 0; y < h; y++) px.set(flipped.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4);
  return px;
}

const quantile = (xs, q) => xs.slice().sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(xs.length * q))];

async function run() {
  const frame = await cameraFrame();
  const { width: w, height: h } = frame;
  const canvas = document.getElementById("pkg");
  const kirinuki = await createKirinuki(canvas, { tasksVisionWasmUrl: WASM, litertWasmUrl: "/bench/browser/vendor/litertjs/core/wasm/", background: [0, 1, 0], backend: BACKEND });

  const times = [];
  let px;
  for (let i = 0; i < FRAMES; i++) {
    const t0 = performance.now();
    await kirinuki.draw(frame);
    // Reading the pixels waits for the GPU, and must happen before the next await: without preserveDrawingBuffer the
    // browser may clear the canvas once it presents it.
    px = readComposite(canvas, kirinuki.backend);
    times.push(performance.now() - t0);
  }
  const mask = await kirinuki.segment(frame);
  kirinuki.close();
  await fetch(`/mask/npm_${kirinuki.backend}_person_f32.png`, { method: "POST", body: mask.person.buffer }).catch(() => {});

  const webgl2 = !!document.createElement("canvas").getContext("webgl2");
  const ref = webgl2 ? await referenceMask(frame) : null;
  let maskDiff = 0, both = 0, either = 0;
  for (let i = 0; ref && i < ref.length; i++) {
    maskDiff = Math.max(maskDiff, Math.abs(ref[i] - mask.person[i]));
    both += ref[i] >= 0.5 && mask.person[i] >= 0.5;
    either += ref[i] >= 0.5 || mask.person[i] >= 0.5;
  }

  const src = frame.getContext("2d").getImageData(0, 0, w, h).data;
  const bg = [0, 255, 0];
  let compositeDiff = 0, off = 0, person = 0;
  for (let i = 0; i < w * h; i++) {
    const p = mask.person[i], o = i * 4;
    person += p >= 0.5;
    let d = 0;
    for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(px[o + c] - (bg[c] * (1 - p) + src[o + c] * p)));
    compositeDiff = Math.max(compositeDiff, d);
    off += d > 2;
  }
  return {
    backend: kirinuki.backend, webgl2,
    frames: FRAMES, size: [canvas.width, canvas.height], mask_size: [mask.width, mask.height],
    // The first frames load the model onto the device, so the latency skips them.
    draw_ms_p50: +quantile(times.slice(10), 0.5).toFixed(2), draw_ms_p95: +quantile(times.slice(10), 0.95).toFixed(2),
    person_share: +(person / (w * h)).toFixed(4), mask_max_abs_diff_vs_reference: ref && +maskDiff.toFixed(5),
    mask_iou_vs_reference: ref && +(both / either).toFixed(5),
    composite_max_abs_diff: +compositeDiff.toFixed(2), composite_pixels_off_by_more_than_2: off,
  };
}

async function report(result) {
  document.body.append("RESULT " + JSON.stringify(result));
  await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(result) }).catch(() => {});
}

run().then((r) => report({ ...r, error: null }), (e) => report({ error: String(e && e.stack || e) }));
