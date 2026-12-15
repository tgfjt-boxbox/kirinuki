import { loadLiteRt, loadAndCompile, Environment } from "./vendor/litertjs/core/dist/index.js";
import { areaResize, modelKind, modelSide, setSize } from "./litert_core.js";
import { gpuSegmenter } from "./litert_gpu.js";
import { compositor } from "./compositor.js";

// How long one 640x480 frame costs on LiteRT.js WebGPU for each of several models, whatever square side each one takes
// (#318, line 3 of the campaign). The path is the one the npm package runs: the frame goes to the GPU, is resized to the
// model's side there, inference and the background probability run on the GPU, the background mask is read back, and
// WebGL composites it over the frame. Only the shapes matter here, so the weights may be untrained.
// Hash: #MODEL,MODEL,.../INPUT/REPEAT, e.g. #hyb8,w175_384/static/2. Models are models/NAME.tflite; listing a baseline
// between candidates interleaves it, so a busy GPU shows up in the baseline too.
const [hashModels, hashInput, hashRepeat] = location.hash.slice(1).split("/");
const MODELS = hashModels ? hashModels.split(",") : ["hyb8"];
const INPUT = hashInput || "static";
const REPEAT = Number(hashRepeat) || 1;
const INPUT_FRAMES = { static: [640, 480, 1, 0], moving: [640, 480, 1.15, 0] };
const WARMUP = 20;
const FRAMES = 100;

const pct = (xs, p) => xs.slice().sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(p * xs.length))];
const stat = (xs) => ({ p50: +pct(xs, 0.5).toFixed(2), p95: +pct(xs, 0.95).toFixed(2) });

function drawFrame(ctx, img, i) {
  const [w, h, scale, shift] = INPUT_FRAMES[INPUT];
  const s = Math.max(w / img.width, h / img.height) * scale;
  const moving = INPUT === "moving";
  const dx = shift + (moving ? 40 * Math.sin(i / 7) : 0);
  const dy = moving ? 20 * Math.cos(i / 11) : 0;
  ctx.drawImage(img, (w - img.width * s) / 2 + dx, (h - img.height * s) / 2 + dy, img.width * s, img.height * s);
}

// One model's own pipeline: setSize first, because gpuSegmenter and compositor bake the side into their shaders and
// buffer sizes when they are built.
async function measure(device, environment, img, canvas, ctx, gl, name) {
  const path = `../../models/${name}.tflite`;
  const bytes = (await fetch(path)).headers.get("Content-Length");
  const model = await loadAndCompile(path, { accelerator: "webgpu", environment });
  const side = modelSide(model);
  setSize(side);
  const segment = gpuSegmenter(device, model, environment, { area: areaResize(name) });
  const composite = compositor(gl);
  const pixel = new Uint8Array(4);
  const seg = [], total = [];
  for (let i = 0; i < WARMUP + FRAMES; i++) {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    drawFrame(ctx, img, i);
    const t0 = performance.now();
    const bg = await segment(canvas);
    const t1 = performance.now();
    composite(canvas, bg);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    const t2 = performance.now();
    if (i >= WARMUP) { seg.push(t1 - t0); total.push(t2 - t0); }
  }
  // The share of the mask that is person, so a model whose graph loaded but whose output is meaningless is visible.
  const bg = await segment(canvas);
  let person = 0;
  for (const v of bg) person += v < 0.5;
  const kind = modelKind(model).name;
  model.delete();
  return { model: name, input: INPUT, side, kind, size_bytes: bytes && Number(bytes),
    frames: FRAMES, person_share: +(person / bg.length).toFixed(4), segment_ms: stat(seg), with_readback_ms: stat(total) };
}

async function main() {
  const out = { userAgent: navigator.userAgent, input: INPUT, repeat: REPEAT, results: [], errors: [] };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    out.gpu = `${adapter.info.vendor} ${adapter.info.architecture}`;
    const device = await adapter.requestDevice({ requiredFeatures: [...adapter.features].filter((f) => f === "shader-f16") });
    await loadLiteRt("./vendor/litertjs/core/wasm/");
    const environment = await Environment.create({ webGpuDevice: device });
    const img = new Image();
    img.src = "../materials/public/office-peace.png";
    await img.decode();
    const [w, h] = INPUT_FRAMES[INPUT];
    const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
    const ctx = canvas.getContext("2d");
    const glCanvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
    const gl = glCanvas.getContext("webgl2");
    for (let k = 0; k < REPEAT; k++)
      for (const name of MODELS) {
        try {
          out.results.push(await measure(device, environment, img, canvas, ctx, gl, name));
        } catch (e) {
          out.errors.push(`${name}: ${String((e && e.stack) || e)}`);
        }
      }
  } catch (e) {
    out.error = String((e && e.stack) || e);
  }
  await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(out) });
  document.body.append("RESULT " + JSON.stringify(out));
}

main();
