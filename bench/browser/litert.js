import { loadLiteRt, loadAndCompile, Environment, getGlobalLiteRt } from "./vendor/litertjs/core/dist/index.js";
import { SIZE, areaResize, modelKind, preprocess, infer } from "./litert_core.js";
import { gpuSegmenter, gpuZoomSegmenter, gpuHandZoomSegmenter, handBoxes, skinBoxes, zoomBox } from "./litert_gpu.js";
import { FilesetResolver, HandLandmarker, ImageSegmenter } from "./vendor/package/vision_bundle.mjs";

const [hashInput, hashRepeat, hashF16, hashModel, hashModes, hashCanvas] = location.hash.slice(1).split("/");
const MODEL = hashModel || "selfie_multiclass_256x256";
const INPUTS = hashInput ? hashInput.split(",") : ["static", "moving", "small"];
const REPEAT = Number(hashRepeat) || 1;
const F16 = hashF16 !== "nof16";
const MODES = hashModes ? hashModes.split(",") : null;
const CPU_CANVAS = hashCanvas === "cpucanvas";
const BACKGROUND = [0, 1, 0];
const WARMUP = 20;
const FRAMES = 100;
const BOX_EMA = 0.3;
const HAND_K = 6;
const SKIN_K = 3;
const FEATHER = 8;
// Frame width, height, the image's scale relative to covering the frame and a horizontal shift. static720 and static1080 are
// static at common camera sizes; nohand is static with the raised hand shifted out of the frame.
const INPUT_FRAMES = {
  static: [640, 480, 1, 0], moving: [640, 480, 1.15, 0], small: [640, 480, 0.5, 0], static720: [1280, 720, 1, 0],
  static1080: [1920, 1080, 1, 0], nohand: [640, 480, 1.2, -192],
};

const pct = (xs, p) => xs.slice().sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(p * xs.length))];
const stat = (xs) => ({ p50: +pct(xs, 0.5).toFixed(2), p95: +pct(xs, 0.95).toFixed(2) });

function drawFrame(ctx, img, input, i) {
  const [w, h, scale, shift] = INPUT_FRAMES[input];
  const s = Math.max(w / img.width, h / img.height) * scale;
  const still = input !== "moving" && input !== "small";
  const dx = shift + (still ? 0 : 40 * Math.sin(i / 7));
  const dy = still ? 0 : 20 * Math.cos(i / 11);
  ctx.drawImage(img, (w - img.width * s) / 2 + dx, (h - img.height * s) / 2 + dy, img.width * s, img.height * s);
}

function compositor(gl) {
  const shader = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, `#version 300 es
    out vec2 uv;
    void main() {
      vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1);
      uv = vec2(p.x, 1.0 - p.y);
      gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    }`));
  gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, `#version 300 es
    precision highp float;
    uniform sampler2D frame;
    uniform highp sampler2D mask;
    uniform highp sampler2D zoomMask;
    uniform vec4 box;
    uniform vec3 background;
    uniform highp sampler2D handMask0;
    uniform highp sampler2D handMask1;
    uniform vec4 handBox[2];
    uniform vec2 feather;
    in vec2 uv;
    out vec4 color;
    float inside(vec4 b, vec2 local) {
      return b.z > 0.0 && all(greaterThanEqual(local, vec2(0.0))) && all(lessThanEqual(local, vec2(1.0))) ? 1.0 : 0.0;
    }
    float edgeWeight(vec4 b) {
      vec2 d = min(uv - b.xy, b.xy + b.zw - uv) * feather;
      return clamp(min(d.x, d.y), 0.0, 1.0);
    }
    void main() {
      float bg = texture(mask, uv).r;
      vec2 zuv = (uv - box.xy) / box.zw;
      if (inside(box, zuv) > 0.0) bg = min(bg, texture(zoomMask, zuv).r);
      vec2 h0 = (uv - handBox[0].xy) / handBox[0].zw, h1 = (uv - handBox[1].xy) / handBox[1].zw;
      float w0 = inside(handBox[0], h0) * edgeWeight(handBox[0]), w1 = inside(handBox[1], h1) * edgeWeight(handBox[1]);
      if (w0 + w1 > 0.0) {
        float hand = (w0 * texture(handMask0, h0).r + w1 * texture(handMask1, h1).r) / (w0 + w1);
        hand = min(hand, bg);
        float a = min(w0 + w1, 1.0);
        bg = a * hand + (1.0 - a) * bg;
      }
      float a = 1.0 - bg;
      color = vec4(mix(background, texture(frame, uv).rgb, a), 1.0);
    }`));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const vao = gl.createVertexArray();
  const tex = (filter) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter],
      [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  };
  const frameTex = tex(gl.LINEAR);
  const maskTex = tex(gl.LINEAR);
  const zoomTex = tex(gl.LINEAR);
  const handTex = [tex(gl.LINEAR), tex(gl.LINEAR)];
  gl.bindTexture(gl.TEXTURE_2D, null);
  const loc = (n) => gl.getUniformLocation(prog, n);

  // mask: a background Float32Array, a gpuZoomSegmenter result { first, second, box } or a gpuHandZoomSegmenter result, which
  // adds hands: [{ box, mask }] blended in over FEATHER pixels of a 640-wide frame (bench/hand_zoom.py). Inside the squares
  // the person probability is the larger of the two passes (6fm, #194), so the second pass only adds.
  return (source, mask) => {
    const zoom = mask instanceof Float32Array ? { first: mask, second: null, box: null } : mask;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, maskTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, SIZE, SIZE, 0, gl.RED, gl.FLOAT, zoom.first);
    if (zoom.box) {
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, zoomTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, SIZE, SIZE, 0, gl.RED, gl.FLOAT, zoom.second);
    }
    const hands = zoom.hands ?? [];
    const handBoxes = new Float32Array(8);
    hands.forEach(({ box, mask: m }, i) => {
      gl.activeTexture(gl.TEXTURE3 + i);
      gl.bindTexture(gl.TEXTURE_2D, handTex[i]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, SIZE, SIZE, 0, gl.RED, gl.FLOAT, m);
      handBoxes.set(box, i * 4);
    });
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, frameTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.uniform1i(loc("frame"), 0);
    gl.uniform1i(loc("mask"), 1);
    gl.uniform1i(loc("zoomMask"), 2);
    gl.uniform4fv(loc("box"), zoom.box ?? [0, 0, 0, 0]);
    gl.uniform3fv(loc("background"), BACKGROUND);
    gl.uniform1i(loc("handMask0"), 3);
    gl.uniform1i(loc("handMask1"), 4);
    gl.uniform4fv(loc("handBox"), handBoxes);
    gl.uniform2f(loc("feather"), 640 / FEATHER, 640 / FEATHER * gl.drawingBufferHeight / gl.drawingBufferWidth);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, null);
  };
}

function agreement(bg, mpMask, w, h) {
  let same = 0, inter = 0, union = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const fy = Math.min(SIZE - 1, Math.max(0, (y + 0.5) * SIZE / h - 0.5)), fx = Math.min(SIZE - 1, Math.max(0, (x + 0.5) * SIZE / w - 0.5));
      const y0 = Math.floor(fy), x0 = Math.floor(fx), y1 = Math.min(SIZE - 1, y0 + 1), x1 = Math.min(SIZE - 1, x0 + 1), wy = fy - y0, wx = fx - x0;
      const v = (bg[y0 * SIZE + x0] * (1 - wx) + bg[y0 * SIZE + x1] * wx) * (1 - wy) + (bg[y1 * SIZE + x0] * (1 - wx) + bg[y1 * SIZE + x1] * wx) * wy;
      const a = v < 0.5, b = mpMask[y * w + x] < 0.5;
      same += a === b;
      inter += a && b;
      union += a || b;
    }
  return { pixel: +(same / (w * h)).toFixed(4), person_iou: +(inter / union).toFixed(4) };
}

async function main() {
  const out = { userAgent: navigator.userAgent, model: MODEL, f16: F16, box_ema: BOX_EMA, cpu_canvas: CPU_CANVAS, results: [], ema_boxes: {}, area_vs_point_max_abs_diff: {} };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    out.gpu = `${adapter.info.vendor} ${adapter.info.architecture}`;
    const device = await adapter.requestDevice({ requiredFeatures: F16 ? [...adapter.features].filter((f) => f === "shader-f16") : [] });
    out.device_features = [...device.features].sort();
    await loadLiteRt("./vendor/litertjs/core/wasm/");
    const environment = await Environment.create({ webGpuDevice: device });
    const model = await loadAndCompile(`../../models/${MODEL}.tflite`, { accelerator: "webgpu", environment });
    const kind = modelKind(model);
    out.model_kind = kind.name;
    out.accelerator = model.options.accelerator;
    const wasmModel = await loadAndCompile(`../../models/${MODEL}.tflite`, { accelerator: "wasm", cpuOptions: { numThreads: 1 }, environment });
    out.wasm_threads = wasmModel.options.cpuOptions.numThreads;
    // loadLiteRt without `threads` loads the non-threaded wasm build; its own count shows numThreads was not exceeded.
    out.wasm_runtime_threads = getGlobalLiteRt().liteRtWasm.getThreadCount();

    const img = new Image();
    img.src = "../materials/public/office-peace.png";
    await img.decode();
    const canvas = Object.assign(document.createElement("canvas"), { width: 640, height: 480 });
    const ctx = canvas.getContext("2d", { willReadFrequently: CPU_CANVAS });
    const smallCtx = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE }).getContext("2d", { willReadFrequently: true });
    const glCanvas = Object.assign(document.createElement("canvas"), { width: 640, height: 480 });
    const gl = glCanvas.getContext("webgl2");
    const composite = compositor(gl);
    const pixel = new Uint8Array(4);
    const host = new Float32Array(SIZE * SIZE * 3);

    drawFrame(ctx, img, "static", 0);
    const fileset = await FilesetResolver.forVisionTasks("./vendor/package/wasm");
    const seg = await ImageSegmenter.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: `../../models/${MODEL}.tflite`, delegate: "GPU" },
      runningMode: "IMAGE", outputConfidenceMasks: true, outputCategoryMask: false,
    });
    const mp = seg.segment(canvas).confidenceMasks[0].getAsFloat32Array().slice();
    if (kind.mediapipeFirstMaskIsPerson) mp.forEach((v, i) => { mp[i] = 1 - v; });
    seg.close();
    preprocess(smallCtx, canvas, host, kind);
    out.mask_agreement_vs_mediapipe = agreement(await infer(model, environment, host, kind), mp, 640, 480);
    const area = areaResize(MODEL);
    const segmentOnGpu = gpuSegmenter(device, model, environment, { area });
    const zoomOnGpu = gpuZoomSegmenter(device, model, environment, { area });
    const zoomAlwaysOnGpu = gpuZoomSegmenter(device, model, environment, { area, maxArea: Infinity });
    const zoomEmaOnGpu = gpuZoomSegmenter(device, model, environment, { area, boxEma: BOX_EMA });
    const zoomEmaAlwaysOnGpu = gpuZoomSegmenter(device, model, environment, { area, boxEma: BOX_EMA, maxArea: Infinity });
    const pointOnGpu = gpuSegmenter(device, model, environment);
    const zoomAlwaysPointOnGpu = gpuZoomSegmenter(device, model, environment, { maxArea: Infinity });
    const landmarkers = await Promise.all(["GPU", "CPU"].map((delegate) => HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "../../models/hand_landmarker.task", delegate }, runningMode: "VIDEO", numHands: 2,
    })));
    const [detect, detectCpu] = landmarkers.map((l) => (source) => l.detectForVideo(source, performance.now()).landmarks);
    // The latest boxes from hand_worker.js, so no frame waits for the search. A search starts on every third frame that finds
    // none running: searching back to back shares the GPU with every frame and pushed p50 to about 30 ms (#171).
    // Only when asked for, so a worker that fails to load cannot stall the other modes.
    const worker = !MODES || MODES.includes("LITERT_WEBGPU_HAND_ZOOM_WORKER_COMPOSITE") ? new Worker("./hand_worker.js", { type: "module" }) : null;
    if (worker) await new Promise((resolve, reject) => { worker.onmessage = resolve; worker.onerror = (e) => reject(new Error(`hand_worker.js: ${e.message}`)); });
    // A failed search is thrown on the next frame, so the run reports it instead of measuring frozen boxes (#174).
    let workerBoxes = [], searching = false, workerFrame = 0, workerError = null;
    const byWorker = (source) => {
      if (workerError) throw new Error(`hand_worker.js: ${workerError}`);
      if (!searching && workerFrame++ % 3 === 0) {
        searching = true;
        const { width, height } = source;
        worker.onmessage = ({ data }) => {
          if (data.error) workerError = data.error;
          else workerBoxes = handBoxes(data.landmarks, width, height, HAND_K);
          searching = false;
        };
        createImageBitmap(source).then((bitmap) => worker.postMessage({ bitmap, ts: performance.now() }, [bitmap]))
          .catch((e) => { workerError = String(e); searching = false; });
      }
      return workerBoxes;
    };
    const byLandmarks = (d) => (source) => handBoxes(d(source), source.width, source.height, HAND_K);
    const handZoom = (options, d = detect) => gpuHandZoomSegmenter(device, model, environment, byLandmarks(d), { area, ...options });
    const bySkin = (source, skin) => skinBoxes(skin, source.width, source.height, SKIN_K);
    const skinZoomOnGpu = kind.skinWgsl ? gpuHandZoomSegmenter(device, model, environment, bySkin, { area, skin: true }) : null;
    const handZoomOnGpu = handZoom(), handZoomDetect3OnGpu = handZoom({ detectEvery: 3 });
    const handZoomDetect3Zoom2OnGpu = handZoom({ detectEvery: 3, zoomEvery: 2 });
    const handZoomCpuDetect = handZoom({}, detectCpu);
    const handZoomWorker = gpuHandZoomSegmenter(device, model, environment, byWorker, { area });
    out.gpu_mask_agreement_vs_mediapipe = agreement(await segmentOnGpu(canvas), mp, 640, 480);
    out.wasm_mask_agreement_vs_mediapipe = agreement(await infer(wasmModel, environment, host, kind), mp, 640, 480);

    const PATHS = {
      LITERT_WEBGPU_COMPOSITE: async () => {
        preprocess(smallCtx, canvas, host, kind);
        return infer(model, environment, host, kind);
      },
      LITERT_WEBGPU_GPUPRE_COMPOSITE: () => segmentOnGpu(canvas),
      LITERT_WEBGPU_GPUPRE_NOUPLOAD_COMPOSITE: () => segmentOnGpu(canvas, undefined, undefined, false),
      LITERT_WEBGPU_ZOOM_COMPOSITE: () => zoomOnGpu(canvas),
      LITERT_WEBGPU_ZOOM_ALWAYS_COMPOSITE: () => zoomAlwaysOnGpu(canvas),
      LITERT_WEBGPU_ZOOM_EMA_COMPOSITE: () => zoomEmaOnGpu(canvas),
      LITERT_WEBGPU_ZOOM_EMA_ALWAYS_COMPOSITE: () => zoomEmaAlwaysOnGpu(canvas),
      LITERT_WEBGPU_GPUPRE_POINT_COMPOSITE: () => pointOnGpu(canvas),
      LITERT_WEBGPU_ZOOM_ALWAYS_POINT_COMPOSITE: () => zoomAlwaysPointOnGpu(canvas),
      LITERT_WEBGPU_HANDS_ONLY_COMPOSITE: async () => {
        detect(canvas);
        return segmentOnGpu(canvas);
      },
      LITERT_WEBGPU_HANDS_ONLY_CPU_COMPOSITE: async () => {
        detectCpu(canvas);
        return segmentOnGpu(canvas);
      },
      LITERT_WEBGPU_HAND_ZOOM_COMPOSITE: () => handZoomOnGpu(canvas),
      LITERT_WEBGPU_HAND_ZOOM_CPU_DETECT_COMPOSITE: () => handZoomCpuDetect(canvas),
      LITERT_WEBGPU_SKIN_ZOOM_COMPOSITE: () => skinZoomOnGpu(canvas),
      LITERT_WEBGPU_HAND_ZOOM_DETECT3_COMPOSITE: () => handZoomDetect3OnGpu(canvas),
      LITERT_WEBGPU_HAND_ZOOM_DETECT3_ZOOM2_COMPOSITE: () => handZoomDetect3Zoom2OnGpu(canvas),
      LITERT_WEBGPU_HAND_ZOOM_WORKER_COMPOSITE: () => handZoomWorker(canvas),
      LITERT_WASM_COMPOSITE: async () => {
        preprocess(smallCtx, canvas, host, kind);
        return infer(wasmModel, environment, host, kind);
      },
    };
    const unknown = (MODES ?? []).filter((m) => !(m in PATHS));
    if (unknown.length) throw new Error(`unknown modes: ${unknown.join(",")}`);
    const unknownInputs = INPUTS.filter((i) => !(i in INPUT_FRAMES));
    if (unknownInputs.length) throw new Error(`unknown inputs: ${unknownInputs.join(",")}`);
    for (const input of INPUTS) {
      [canvas.width, canvas.height] = INPUT_FRAMES[input];
      [glCanvas.width, glCanvas.height] = INPUT_FRAMES[input];
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      drawFrame(ctx, img, input, 0);
      const areaBg = await segmentOnGpu(canvas), pointBg = await pointOnGpu(canvas);
      out.area_vs_point_max_abs_diff[input] = +areaBg.reduce((m, v, i) => Math.max(m, Math.abs(v - pointBg[i])), 0).toFixed(4);
      for (let k = 0; k < REPEAT; k++)
        for (const [mode, segment] of Object.entries(PATHS).filter(([m]) => !MODES || MODES.includes(m))) {
          const seg = [], total = [];
          let zoomed = 0, hands = 0;
          for (let i = 0; i < WARMUP + FRAMES; i++) {
            ctx.fillStyle = "#000";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            drawFrame(ctx, img, input, i);
            const t0 = performance.now();
            const bg = await segment();
            const t1 = performance.now();
            composite(canvas, bg);
            gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
            const t2 = performance.now();
            if (i >= WARMUP) { seg.push(t1 - t0); total.push(t2 - t0); zoomed += !!bg.box; hands += bg.hands?.length ?? 0; }
            if (mode === "LITERT_WEBGPU_ZOOM_EMA_ALWAYS_COMPOSITE" && k === 0)
              (out.ema_boxes[input] ??= []).push({ raw: zoomBox(bg.first, { maxArea: Infinity }), box: bg.box && [...bg.box] });
          }
          out.results.push({ mode, input, frames: FRAMES, zoomed_frames: zoomed, hand_boxes: hands, segment_ms: stat(seg), with_readback_ms: stat(total) });
        }
    }
    landmarkers.forEach((l) => l.close());
    model.delete();
    wasmModel.delete();
  } catch (e) {
    out.error = String(e && e.stack || e);
  }
  await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(out) });
  document.body.append("RESULT " + JSON.stringify(out));
}
main();
