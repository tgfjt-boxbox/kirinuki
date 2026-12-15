import { Tensor } from "./vendor/litertjs/core/dist/index.js";

// The square side the model takes and returns. Every other module reads it through this binding, and the ones that bake
// it into a shader or a buffer size do so inside their factory functions, so a page that runs a model of another side
// calls setSize(modelSide(model)) once, before it builds a compositor or a gpuSegmenter (#318).
export let SIZE = 256;

export function setSize(side) {
  SIZE = side;
}

export const modelSide = (model) => {
  const [n, h, w, c] = model.getInputDetails()[0].shape;
  if (n !== 1 || h !== w || c !== 3) throw new Error(`input shape ${[n, h, w, c]} is not one square RGB image`);
  return h;
};

// The two MediaPipe models differ in input range and output, and the graph's output channel count tells them apart, fine-tuned
// exports included. MediaPipe feeds multiclass RGB in [-1, 1] ([0, 1] drops the mask agreement to person IoU 0.985) and takes
// the background as the softmax of channel 0 of its 6 logits. selfie_segmenter takes [0, 1] and ends in a LOGISTIC, so its one
// channel is already the person probability; MediaPipe's first confidence mask follows the output, so for it that is the person too.
const KINDS = {
  6: {
    name: "multiclass", scale: 2, offset: -1, mediapipeFirstMaskIsPerson: false,
    background: (out, i) => {
      const o = i * 6;
      let m = out[o];
      for (let c = 1; c < 6; c++) m = Math.max(m, out[o + c]);
      let t = 0;
      for (let c = 0; c < 6; c++) t += Math.exp(out[o + c] - m);
      return Math.exp(out[o] - m) / t;
    },
    wgsl: `let o = i * 6u;
  var m = out[o];
  for (var c = 1u; c < 6u; c++) { m = max(m, out[o + c]); }
  var t = 0.0;
  for (var c = 0u; c < 6u; c++) { t += exp(out[o + c] - m); }
  bg[i] = exp(out[o] - m) / t;`,
    // 1 where body skin (channel 2) wins the argmax, 2 where face skin (channel 3) does; skinBoxes in litert_gpu.js reads it (#161).
    skinWgsl: `var best = 0u;
  for (var c = 1u; c < 6u; c++) { if (out[o + c] > out[o + best]) { best = c; } }
  skin[i] = select(0.0, f32(best) - 1.0, best == 2u || best == 3u);`,
  },
  1: { name: "selfie_segmenter", scale: 1, offset: 0, mediapipeFirstMaskIsPerson: true, background: (out, i) => 1 - out[i], wgsl: "bg[i] = 1.0 - out[i];" },
};

// MediaPipe resizes the frame for Google's models with one bilinear tap per output pixel; our exports were trained on PIL's
// BILINEAR resize (train/run.py), which averages the whole footprint. Each model's GPU path resizes the way it was fed: the
// other way costs a student 0.0077 and multiclass 0.0049 of HaGRID peace_300 fingers (#132).
const MEDIAPIPE_MODELS = ["selfie_multiclass_256x256", "selfie_segmenter"];
export const areaResize = (modelName) => !MEDIAPIPE_MODELS.includes(modelName);

export function modelKind(model) {
  const channels = model.getOutputDetails()[0].shape.at(-1);
  const kind = KINDS[channels];
  if (!kind) throw new Error(`no model kind with ${channels} output channels`);
  return kind;
}

export function preprocess(smallCtx, frame, host, kind) {
  smallCtx.drawImage(frame, 0, 0, SIZE, SIZE);
  const px = smallCtx.getImageData(0, 0, SIZE, SIZE).data;
  const a = kind.scale / 255;
  for (let i = 0, j = 0; i < px.length; i += 4, j += 3) {
    host[j] = px[i] * a + kind.offset;
    host[j + 1] = px[i + 1] * a + kind.offset;
    host[j + 2] = px[i + 2] * a + kind.offset;
  }
}

export async function infer(model, environment, host, kind) {
  const onWasm = model.options.accelerator === "wasm";
  const input = new Tensor(host, [1, SIZE, SIZE, 3], environment);
  const modelIn = onWasm ? input : await input.moveTo("webgpu");
  const [res] = await model.run(modelIn);
  modelIn.delete();
  const cpu = onWasm ? res : await res.moveTo("wasm");
  const all = cpu.toTypedArray();
  cpu.delete();
  const bg = new Float32Array(SIZE * SIZE);
  for (let i = 0; i < bg.length; i++) bg[i] = kind.background(all, i);
  return bg;
}
