import { FilesetResolver, ImageSegmenter } from "@mediapipe/tasks-vision";

const DEFAULTS = {
  modelUrl: new URL("./kirinuki.tflite", import.meta.url).href,
  tasksVisionWasmUrl: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm",
  litertWasmUrl: "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/",
  background: [0, 1, 0],
  backend: "auto",
};

const VERTEX = `#version 300 es
out vec2 uv;
void main() {
  vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  uv = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

// The confidence mask is the person probability at the source's size, so it blends the frame over the background directly.
const FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D frame;
uniform highp sampler2D mask;
uniform vec3 background;
in vec2 uv;
out vec4 color;
void main() {
  float person = texelFetch(mask, ivec2(uv * vec2(textureSize(mask, 0))), 0).r;
  color = vec4(mix(background, texture(frame, uv).rgb, person), 1.0);
}`;

function compositor(gl, background) {
  const shader = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, VERTEX));
  gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FRAGMENT));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const vao = gl.createVertexArray();
  const frameTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, frameTex);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  const loc = (n) => gl.getUniformLocation(prog, n);
  // MediaPipe draws on the same context, so every call sets the state it needs instead of trusting what is bound.
  return (source, maskTex) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    for (const cap of [gl.BLEND, gl.SCISSOR_TEST, gl.DEPTH_TEST, gl.STENCIL_TEST, gl.CULL_FACE]) gl.disable(cap);
    gl.colorMask(true, true, true, true);
    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, maskTex);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, frameTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.uniform1i(loc("frame"), 0);
    gl.uniform1i(loc("mask"), 1);
    gl.uniform3fv(loc("background"), background);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, null);
  };
}

const sizeOf = (source) => [
  source.videoWidth || source.naturalWidth || source.width,
  source.videoHeight || source.naturalHeight || source.height,
];

// MediaPipe's image segmenter needs WebGL even on its CPU delegate, so without a hardware WebGL2 (no GPU, a blocklisted
// driver) the CPU backend runs the model on LiteRT.js's WASM build and does the resizing and blending on 2D canvases.
function hasHardwareWebGL2() {
  const gl = document.createElement("canvas").getContext("webgl2", { failIfMajorPerformanceCaveat: true });
  gl?.getExtension("WEBGL_lose_context")?.loseContext();
  return !!gl;
}

async function gpuBackend(canvas, { modelUrl, tasksVisionWasmUrl, background }) {
  const fileset = await FilesetResolver.forVisionTasks(tasksVisionWasmUrl);
  // Sharing the output canvas puts the masks on its WebGL2 context, so the composite reads them without a copy to the CPU.
  const segmenter = await ImageSegmenter.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
    canvas,
    runningMode: "VIDEO",
    outputConfidenceMasks: true,
    outputCategoryMask: false,
  });
  const gl = canvas.getContext("webgl2");
  if (!gl) throw new Error("kirinuki: the output canvas has no WebGL2 context.");
  const composite = compositor(gl, background);
  let timestamp = 0;
  return {
    // The masks live only inside segmentForVideo's callback, so `use` reads what it needs there.
    withMask(source, use) {
      // segmentForVideo rejects a timestamp that is not larger than the last one.
      timestamp = Math.max(performance.now(), timestamp + 1);
      let out;
      segmenter.segmentForVideo(source, timestamp, (result) => {
        const mask = result.confidenceMasks[0];
        out = use({ person: () => mask.getAsFloat32Array(), draw: () => composite(source, mask.getAsWebGLTexture()) });
      });
      return out;
    },
    close: () => segmenter.close(),
  };
}

// After a failed GPU start the output canvas can already hold MediaPipe's WebGL2 context, and a canvas with one kind of
// context gives no other, so the CPU backend then blends on a hidden 2D canvas and copies it out through WebGL2.
function output2d(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (ctx) return { ctx, present: () => {} };
  const gl = canvas.getContext("webgl2");
  if (!gl) throw new Error("kirinuki: the output canvas has neither a 2D nor a WebGL2 context.");
  const hidden = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const composite = compositor(gl, [0, 0, 0]);
  const opaque = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, opaque);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([255]));
  gl.bindTexture(gl.TEXTURE_2D, null);
  return { ctx: hidden, present: () => composite(hidden.canvas, opaque) };
}

let liteRtLoaded;

async function cpuBackend(canvas, { modelUrl, litertWasmUrl, background }) {
  // Imported here so that pages on the GPU backend never download LiteRT.js.
  const { loadLiteRt, loadAndCompile, Tensor } = await import("@litertjs/core");
  // LiteRT.js throws if it is loaded a second time, so every CPU instance in the page shares the first load.
  liteRtLoaded ??= loadLiteRt(litertWasmUrl).catch((e) => {
    liteRtLoaded = undefined;
    throw e;
  });
  await liteRtLoaded;
  const model = await loadAndCompile(modelUrl, { accelerator: "wasm" });
  const [, size] = model.getInputDetails()[0].shape;
  const small = Object.assign(document.createElement("canvas"), { width: size, height: size })
    .getContext("2d", { willReadFrequently: true });
  const { ctx, present } = output2d(canvas);
  const input = new Float32Array(size * size * 3);
  const bg = background.map((c) => c * 255);

  // The model takes RGB in [0, 1] and ends in a logistic, so its one channel is the person probability.
  async function infer(source) {
    small.drawImage(source, 0, 0, size, size);
    const px = small.getImageData(0, 0, size, size).data;
    for (let i = 0, j = 0; i < px.length; i += 4, j += 3) {
      input[j] = px[i] / 255;
      input[j + 1] = px[i + 1] / 255;
      input[j + 2] = px[i + 2] / 255;
    }
    const tensor = new Tensor(input, [1, size, size, 3]);
    const [out] = await model.run(tensor);
    tensor.delete();
    const person = out.toTypedArray().slice();
    out.delete();
    return person;
  }

  // Bilinear, pixel centers aligned: the model's output stretched to the source's size, as MediaPipe returns it.
  function upsample(small, w, h) {
    const person = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const fy = Math.min(Math.max((y + 0.5) * size / h - 0.5, 0), size - 1);
      const y0 = Math.floor(fy), y1 = Math.min(y0 + 1, size - 1), ty = fy - y0;
      for (let x = 0; x < w; x++) {
        const fx = Math.min(Math.max((x + 0.5) * size / w - 0.5, 0), size - 1);
        const x0 = Math.floor(fx), x1 = Math.min(x0 + 1, size - 1), tx = fx - x0;
        const top = small[y0 * size + x0] * (1 - tx) + small[y0 * size + x1] * tx;
        const bottom = small[y1 * size + x0] * (1 - tx) + small[y1 * size + x1] * tx;
        person[y * w + x] = top * (1 - ty) + bottom * ty;
      }
    }
    return person;
  }

  function draw(source, person) {
    const { width, height } = canvas;
    if (ctx.canvas.width !== width || ctx.canvas.height !== height) Object.assign(ctx.canvas, { width, height });
    ctx.drawImage(source, 0, 0, width, height);
    const image = ctx.getImageData(0, 0, width, height);
    const px = image.data;
    for (let i = 0, o = 0; i < person.length; i++, o += 4) {
      const p = person[i], q = 1 - p;
      px[o] = bg[0] * q + px[o] * p;
      px[o + 1] = bg[1] * q + px[o + 1] * p;
      px[o + 2] = bg[2] * q + px[o + 2] * p;
    }
    ctx.putImageData(image, 0, 0);
    present();
  }

  return {
    async withMask(source, use) {
      const person = upsample(await infer(source), canvas.width, canvas.height);
      return use({ person: () => person, draw: () => draw(source, person) });
    },
    close: () => model.delete(),
  };
}

const BACKENDS = { gpu: gpuBackend, cpu: cpuBackend };

export async function createKirinuki(canvas, options = {}) {
  const settings = { ...DEFAULTS, ...options };
  const auto = settings.backend === "auto";
  let backend = auto ? (hasHardwareWebGL2() ? "gpu" : "cpu") : settings.backend;
  if (!BACKENDS[backend]) throw new Error(`kirinuki: backend must be "auto", "gpu" or "cpu", not ${JSON.stringify(settings.backend)}.`);
  let impl;
  try {
    impl = await BACKENDS[backend](canvas, settings);
  } catch (e) {
    // A driver can pass hasHardwareWebGL2 and still fail MediaPipe's GPU start.
    if (!auto || backend !== "gpu") throw e;
    console.warn("kirinuki: the GPU backend failed to start, so auto falls back to the CPU backend.", e);
    backend = "cpu";
    impl = await cpuBackend(canvas, settings);
  }
  let width, height;

  function run(source, use) {
    const [w, h] = sizeOf(source);
    if (!(w > 0 && h > 0)) throw new Error("kirinuki: the source has no size yet; wait for the video's loadedmetadata.");
    if (width === undefined) {
      [width, height] = [w, h];
      Object.assign(canvas, { width, height });
    } else if (w !== width || h !== height) {
      throw new Error(`kirinuki: the source changed size from ${width}x${height} to ${w}x${h}; create a new instance.`);
    }
    return impl.withMask(source, use);
  }

  return {
    backend,
    async segment(source) {
      return run(source, (mask) => ({ width, height, person: mask.person().slice() }));
    },
    async draw(source) {
      await run(source, (mask) => mask.draw());
    },
    close() {
      impl.close();
    },
  };
}
