import { loadLiteRt, getGlobalLiteRtPromise, loadAndCompile, Environment } from "@litertjs/core";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import { areaResize } from "./litert_core.js";
import { gpuHandZoomSegmenter, handBoxes } from "./litert_gpu.js";
import { compositor } from "./compositor.js";

const MODEL = "selfie_multiclass_256x256";
const HAND_K = 6;
// The hand search costs more than the segmentation, so it runs every third frame and the boxes are reused in between.
const DETECT_EVERY = 3;
const DEFAULTS = {
  modelUrl: `https://storage.googleapis.com/mediapipe-models/image_segmenter/${MODEL}/float32/latest/${MODEL}.tflite`,
  handModelUrl: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
  litertWasmUrl: "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/",
  tasksVisionWasmUrl: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm",
};

async function requestDevice() {
  if (!navigator.gpu) throw new Error("kirinuki: this browser does not support WebGPU.");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("kirinuki: no WebGPU adapter is available; the GPU may be disabled.");
  return adapter.requestDevice({ requiredFeatures: [...adapter.features].filter((f) => f === "shader-f16") });
}

const sizeOf = (source) => [
  source.videoWidth || source.naturalWidth || source.width,
  source.videoHeight || source.naturalHeight || source.height,
];

export async function createKirinuki(canvas, options = {}) {
  const { modelUrl, handModelUrl, litertWasmUrl, tasksVisionWasmUrl, device = await requestDevice() } = { ...DEFAULTS, ...options };
  await (getGlobalLiteRtPromise() ?? loadLiteRt(litertWasmUrl));
  const environment = await Environment.create({ webGpuDevice: device });
  const model = await loadAndCompile(modelUrl, { accelerator: "webgpu", environment });
  const fileset = await FilesetResolver.forVisionTasks(tasksVisionWasmUrl);
  const landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: handModelUrl, delegate: "GPU" }, runningMode: "VIDEO", numHands: 2,
  });

  const gl = canvas.getContext("webgl2");
  if (!gl) throw new Error("kirinuki: the output canvas has no WebGL2 context.");
  const composite = compositor(gl);
  let frame, ctx, segmenter, width, height, timestamp = 0;

  // The segmenter and the hand search read width and height off a canvas, which a <video> or an ImageBitmap may not have.
  function prepare(source) {
    const [w, h] = sizeOf(source);
    if (!(w > 0 && h > 0)) throw new Error("kirinuki: the source has no size yet; wait for the video's loadedmetadata.");
    if (!frame) {
      [width, height] = [w, h];
      frame = Object.assign(document.createElement("canvas"), { width, height });
      ctx = frame.getContext("2d");
      Object.assign(canvas, { width, height });
      const findBoxes = (input) => {
        // detectForVideo rejects a timestamp that is not larger than the last one.
        timestamp = Math.max(performance.now(), timestamp + 1);
        return handBoxes(landmarker.detectForVideo(input, timestamp).landmarks, width, height, HAND_K);
      };
      segmenter = gpuHandZoomSegmenter(device, model, environment, findBoxes, { area: areaResize(MODEL), detectEvery: DETECT_EVERY });
    } else if (w !== width || h !== height) {
      throw new Error(`kirinuki: the source changed size from ${width}x${height} to ${w}x${h}; create a new instance.`);
    }
    ctx.drawImage(source, 0, 0, width, height);
  }

  async function segment(source) {
    prepare(source);
    return segmenter(frame);
  }

  return {
    segment,
    async draw(source) {
      const result = await segment(source);
      composite(frame, result);
      return result;
    },
    close() {
      landmarker.close();
      model.delete();
    },
  };
}
