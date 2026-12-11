import { createKirinuki } from "../npm/index.js";

const WINDOW = 30;
const SELFTEST = location.hash === "#selftest";
const SELFTEST_FRAMES = 60;

const status = document.getElementById("status");
const out = document.getElementById("out");

// serve_latency.py answers /hold only after /result arrives, so `chrome --dump-dom` waits for the selftest to finish.
if (SELFTEST) document.body.append(Object.assign(new Image(), { src: "/hold", hidden: true, alt: "" }));

const median = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];

async function start() {
  const kirinuki = await createKirinuki(out, {
    tasksVisionWasmUrl: "../bench/browser/vendor/package/wasm",
    litertWasmUrl: "../bench/browser/vendor/litertjs/core/wasm/",
  });

  status.textContent = "カメラの許可を待っています…";
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  const video = Object.assign(document.createElement("video"), { srcObject: stream, muted: true, playsInline: true });
  await video.play();

  // The GPU backend draws on WebGL2 and the CPU backend (no hardware WebGL2) on a 2D canvas.
  const gl = kirinuki.backend === "gpu" ? out.getContext("webgl2") : null;
  const pixel = new Uint8Array(4);
  const times = [];
  let frames = 0;
  for (;;) {
    const t0 = performance.now();
    await kirinuki.draw(video);
    // Reading one pixel waits for the GPU, so the time covers the whole frame and not only its submission.
    gl?.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    times.push(performance.now() - t0);
    if (times.length > WINDOW) times.shift();
    frames++;
    status.textContent = `1フレームの処理 ${median(times).toFixed(1)} ms（直近${times.length}フレームの中央値、${kirinuki.backend.toUpperCase()}）`;
    if (SELFTEST && frames === SELFTEST_FRAMES) {
      const result = { backend: kirinuki.backend, frames, median_ms: +median(times).toFixed(2), size: [out.width, out.height], ...colors(out, gl) };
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
function colors(canvas, gl) {
  const { width: w, height: h } = canvas;
  let px = new Uint8Array(w * h * 4);
  if (gl) gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
  else px = canvas.getContext("2d").getImageData(0, 0, w, h).data;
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
