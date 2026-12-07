import { loadLiteRt, loadAndCompile, Environment } from "../bench/browser/vendor/litertjs/core/dist/index.js";
import { areaResize } from "../bench/browser/litert_core.js";
import { gpuHandZoomSegmenter, handBoxes } from "../bench/browser/litert_gpu.js";
import { compositor } from "../bench/browser/compositor.js";
import { FilesetResolver, HandLandmarker } from "../bench/browser/vendor/package/vision_bundle.mjs";

const MODEL = "selfie_multiclass_256x256";
const HAND_K = 6;
// The hand search costs more than the segmentation; searching every third frame and reusing the boxes in between is the
// DETECT3 mode of bench/browser/litert.js.
const DETECT_EVERY = 3;
const WINDOW = 30;
const SELFTEST = location.hash === "#selftest";
const SELFTEST_FRAMES = 60;

const status = document.getElementById("status");
const out = document.getElementById("out");

// serve_latency.py answers /hold only after /result arrives, so `chrome --dump-dom` waits for the selftest to finish.
if (SELFTEST) document.body.append(Object.assign(new Image(), { src: "/hold", hidden: true, alt: "" }));

const median = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];

async function start() {
  if (!navigator.gpu) throw new Error("このブラウザは WebGPU に対応していません。Chrome か Edge の新しい版で開いてください。");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("WebGPU のアダプタを取得できませんでした。GPU が無効になっている可能性があります。");
  const device = await adapter.requestDevice({ requiredFeatures: [...adapter.features].filter((f) => f === "shader-f16") });

  await loadLiteRt("../bench/browser/vendor/litertjs/core/wasm/");
  const environment = await Environment.create({ webGpuDevice: device });
  const model = await loadAndCompile(`../models/${MODEL}.tflite`, { accelerator: "webgpu", environment });
  const fileset = await FilesetResolver.forVisionTasks("../bench/browser/vendor/package/wasm");
  const landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: "../models/hand_landmarker.task", delegate: "GPU" }, runningMode: "VIDEO", numHands: 2,
  });

  status.textContent = "カメラの許可を待っています…";
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  const video = Object.assign(document.createElement("video"), { srcObject: stream, muted: true, playsInline: true });
  await video.play();
  const { videoWidth: width, videoHeight: height } = video;

  // The segmenter and the hand search read width and height off a canvas, which a <video> does not have.
  const frame = Object.assign(document.createElement("canvas"), { width, height });
  const ctx = frame.getContext("2d");
  Object.assign(out, { width, height });
  const gl = out.getContext("webgl2");
  const composite = compositor(gl);
  const findBoxes = (source) => handBoxes(landmarker.detectForVideo(source, performance.now()).landmarks, width, height, HAND_K);
  const segment = gpuHandZoomSegmenter(device, model, environment, findBoxes, { area: areaResize(MODEL), detectEvery: DETECT_EVERY });

  const pixel = new Uint8Array(4);
  const times = [];
  let frames = 0, handsSeen = 0;
  for (;;) {
    ctx.drawImage(video, 0, 0, width, height);
    const t0 = performance.now();
    const bg = await segment(frame);
    composite(frame, bg);
    // Reading one pixel waits for the GPU, so the time covers the whole frame and not only its submission.
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    times.push(performance.now() - t0);
    if (times.length > WINDOW) times.shift();
    frames++;
    handsSeen += bg.hands.length > 0;
    status.textContent = `1フレームの処理 ${median(times).toFixed(1)} ms（直近${times.length}フレームの中央値）・手 ${bg.hands.length}`;
    if (SELFTEST && frames === SELFTEST_FRAMES) {
      const result = { frames, median_ms: +median(times).toFixed(2), hands_seen: handsSeen, ...colors(gl) };
      // serve_latency.py --mask-dir keeps the last composite for a look; it must arrive before /result stops the server.
      const png = await new Promise((resolve) => out.toBlob(resolve));
      await fetch("/mask/demo_selftest.png", { method: "POST", body: png }).catch(() => {});
      return result;
    }
    await new Promise((resolve) => video.requestVideoFrameCallback(resolve));
  }
}

// Whether the composite is more than one flat color, and how much of it is the replaced background (green
// within 16 levels: the mask is soft, so few pixels are exactly pure green).
function colors(gl) {
  const { drawingBufferWidth: w, drawingBufferHeight: h } = gl;
  const px = new Uint8Array(w * h * 4);
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
  const seen = new Set();
  let green = 0;
  for (let i = 0; i < px.length; i += 4) {
    seen.add((px[i] << 16) | (px[i + 1] << 8) | px[i + 2]);
    green += px[i] < 16 && px[i + 1] > 239 && px[i + 2] < 16;
  }
  return { distinct_colors: seen.size, not_uniform: seen.size > 1, background_fraction: +(green / (w * h)).toFixed(4) };
}

async function report(result) {
  if (!SELFTEST) return;
  document.body.append("RESULT " + JSON.stringify(result));
  await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(result) }).catch(() => {});
}

start().then(
  (result) => report({ ...result, error: null }),
  (e) => {
    status.textContent = `止まりました: ${e.message ?? e}`;
    return report({ frames: 0, median_ms: null, hands_seen: 0, error: String(e && e.stack || e) });
  },
);
