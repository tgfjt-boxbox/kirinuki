import { createKirinuki } from "../npm/index.js";

const WINDOW = 30;
// Hash words: "selftest" runs SELFTEST_FRAMES frames and reports; "video" uses the video weights. They lose to the default
// weights on other people moving fast or swapping in (bench/results/2026-12-14-ep-sequence).
const words = location.hash.slice(1).split(",");
const SELFTEST = words.includes("selftest");
const VIDEO = words.includes("video");
const SELFTEST_FRAMES = 60;

const status = document.getElementById("status");
const out = document.getElementById("out");

// serve_latency.py answers /hold only after /result arrives, so `chrome --dump-dom` waits for the selftest to finish.
if (SELFTEST) document.body.append(Object.assign(new Image(), { src: "/hold", hidden: true, alt: "" }));

const median = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];

async function start() {
  const kirinuki = await createKirinuki(out, {
    litertWasmUrl: "../bench/browser/vendor/litertjs/core/wasm/",
    video: VIDEO,
  });

  status.textContent = "カメラの許可を待っています…";
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  const video = Object.assign(document.createElement("video"), { srcObject: stream, muted: true, playsInline: true });
  await video.play();

  const times = [];
  let frames = 0;
  for (;;) {
    const t0 = performance.now();
    await kirinuki.draw(video);
    // Reading one pixel waits for the GPU, so the time covers the whole frame and not only its submission.
    readPixels(out, 1, 1);
    times.push(performance.now() - t0);
    if (times.length > WINDOW) times.shift();
    frames++;
    status.textContent = `1フレームの処理 ${median(times).toFixed(1)} ms（直近${times.length}フレームの中央値、${kirinuki.backend.toUpperCase()}、${VIDEO ? "動画用の重み" : "既定の重み"}）`;
    if (SELFTEST && frames === SELFTEST_FRAMES) {
      const result = { backend: kirinuki.backend, video: VIDEO, frames, median_ms: +median(times).toFixed(2), size: [out.width, out.height], ...colors(out) };
      // serve_latency.py --mask-dir keeps the last composite for a look; it must arrive before /result stops the server.
      const png = await new Promise((resolve) => out.toBlob(resolve));
      await fetch("/mask/demo_selftest.png", { method: "POST", body: png }).catch(() => {});
      return result;
    }
    await new Promise((resolve) => video.requestVideoFrameCallback(resolve));
  }
}

// The top-left w x h pixels of the output, whichever context the package drew with.
function readPixels(canvas, w, h) {
  const probe = Object.assign(document.createElement("canvas"), { width: w, height: h }).getContext("2d", { willReadFrequently: true });
  probe.drawImage(canvas, 0, 0, w, h, 0, 0, w, h);
  return probe.getImageData(0, 0, w, h).data;
}

// Whether the composite is more than one flat color, and how much of it is the replaced background (green
// within 16 levels: the mask is soft, so few pixels are exactly pure green).
function colors(canvas) {
  const { width: w, height: h } = canvas;
  const px = readPixels(canvas, w, h);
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
    return report({ frames: 0, median_ms: null, error: String(e && e.stack || e) });
  },
);
