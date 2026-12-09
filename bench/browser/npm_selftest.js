import { createKirinuki } from "@tgfjt-boxbox/kirinuki";
import { FilesetResolver, ImageSegmenter } from "./vendor/package/vision_bundle.mjs";

const FRAMES = 5;
const WASM = "/bench/browser/vendor/package/wasm";
const MODEL = new URL("./.npm-build/sg_gs384_s0.tflite", import.meta.url).href;

// The same model on its own ImageSegmenter, read back on the CPU: what the package's mask should be.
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

async function run() {
  const image = new Image();
  image.src = "/bench/materials/public/office-peace.png";
  await image.decode();
  const { naturalWidth: w, naturalHeight: h } = image;
  const canvas = document.getElementById("pkg");
  const kirinuki = await createKirinuki(canvas, { tasksVisionWasmUrl: WASM, background: [0, 1, 0] });
  const gl = canvas.getContext("webgl2");

  const px = new Uint8Array(w * h * 4);
  for (let i = 0; i < FRAMES; i++) {
    await kirinuki.draw(image);
    // Read before the next await: without preserveDrawingBuffer the browser may clear the canvas once it presents it.
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
  }
  const mask = await kirinuki.segment(image);
  kirinuki.close();

  const ref = await referenceMask(image);
  let maskDiff = 0;
  for (let i = 0; i < ref.length; i++) maskDiff = Math.max(maskDiff, Math.abs(ref[i] - mask.person[i]));

  const frame = Object.assign(document.createElement("canvas"), { width: w, height: h }).getContext("2d");
  frame.drawImage(image, 0, 0);
  const src = frame.getImageData(0, 0, w, h).data;
  const bg = [0, 255, 0];
  let compositeDiff = 0, off = 0, person = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const p = mask.person[y * w + x], o = ((h - 1 - y) * w + x) * 4, f = (y * w + x) * 4;
      person += p >= 0.5;
      let d = 0;
      for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(px[o + c] - (bg[c] * (1 - p) + src[f + c] * p)));
      compositeDiff = Math.max(compositeDiff, d);
      off += d > 2;
    }
  return {
    frames: FRAMES, size: [canvas.width, canvas.height], mask_size: [mask.width, mask.height],
    person_share: +(person / (w * h)).toFixed(4), mask_max_abs_diff_vs_reference: +maskDiff.toFixed(5),
    composite_max_abs_diff: +compositeDiff.toFixed(2), composite_pixels_off_by_more_than_2: off,
  };
}

async function report(result) {
  document.body.append("RESULT " + JSON.stringify(result));
  await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(result) }).catch(() => {});
}

run().then((r) => report({ ...r, error: null }), (e) => report({ error: String(e && e.stack || e) }));
