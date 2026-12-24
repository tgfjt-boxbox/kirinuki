import { loadLiteRt, loadAndCompile, Environment, Tensor } from "@litertjs/core";

const DEFAULTS = {
  litertWasmUrl: "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/",
  background: [0, 1, 0],
  backend: "auto",
  video: false,
};

const sizeOf = (source) => [
  source.videoWidth || source.naturalWidth || source.width,
  source.videoHeight || source.naturalHeight || source.height,
];

// The video model's previous mask is emptied, as on a first frame, when the frame changes this much from the last one: the
// mean |difference| of the two frames shrunk to GRAY_W x GRAY_H gray in [0, 1]. A new person or a cut keeps the last
// person's shape for about 5 frames otherwise (#304); on the camera clips the video model was tested on, no frame comes
// near it (largest 0.043, against 0.14 and more at a cut, #306).
const SCENE_CHANGE = 0.06;
const GRAY_W = 32, GRAY_H = 24;

let liteRtLoaded;

// LiteRT.js throws if it is loaded a second time, so every instance in the page shares the first load.
function loadRuntime(litertWasmUrl) {
  liteRtLoaded ??= loadLiteRt(litertWasmUrl).catch((e) => {
    liteRtLoaded = undefined;
    throw e;
  });
  return liteRtLoaded;
}

// The model was trained on PIL's BILINEAR resize, which averages each output pixel's footprint, so the GPU averages a grid
// of bilinear taps over it. One tap per pixel, as MediaPipe resizes, loses fingers (#132).
// The video model takes its own last output as a 4th input channel (#273, #292, #370).
const resizeShader = (size, video) => /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> pixels: array<f32>;
${video ? `@group(0) @binding(3) var<storage, read> last: array<f32>;
@group(0) @binding(4) var<storage, read> keep: array<f32, 1>;` : ""}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${size}u || id.y >= ${size}u) { return; }
  let cell = 1.0 / ${size}.0;
  let n = max(vec2u(1u), vec2u(ceil(cell * vec2f(textureDimensions(frame)))));
  var sum = vec3f(0.0);
  for (var j = 0u; j < n.y; j++) {
    for (var i = 0u; i < n.x; i++) {
      sum += textureSampleLevel(frame, smp, (vec2f(id.xy) + (vec2f(f32(i), f32(j)) + 0.5) / vec2f(n)) * cell, 0.0).rgb;
    }
  }
  let i = id.y * ${size}u + id.x;
  let o = i * ${video ? 4 : 3}u;
  let c = sum / f32(n.x * n.y);
  pixels[o] = c.r;
  pixels[o + 1u] = c.g;
  pixels[o + 2u] = c.b;
${video ? "  pixels[o + 3u] = keep[0] * last[i];" : ""}
}`;

// `cells` shrinks the frame to GRAY_W x GRAY_H gray, one invocation per cell, keeps it for the next frame and leaves each
// cell's change in `diff`; `decide` sums them in one workgroup and writes keep[0]: 1, or 0 when the frame changed by more
// than SCENE_CHANGE and the previous mask must not be read.
const changeShader = /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> gray: array<f32, ${GRAY_W * GRAY_H}>;
@group(0) @binding(3) var<storage, read_write> diff: array<f32, ${GRAY_W * GRAY_H}>;
@group(0) @binding(4) var<storage, read_write> keep: array<f32, 1>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(8, 8)
fn cells(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${GRAY_W}u || id.y >= ${GRAY_H}u) { return; }
  let cell = 1.0 / vec2f(${GRAY_W}.0, ${GRAY_H}.0);
  let n = max(vec2u(1u), vec2u(ceil(cell * vec2f(textureDimensions(frame)))));
  var sum = vec3f(0.0);
  for (var j = 0u; j < n.y; j++) {
    for (var i = 0u; i < n.x; i++) {
      sum += textureSampleLevel(frame, smp, (vec2f(id.xy) + (vec2f(f32(i), f32(j)) + 0.5) / vec2f(n)) * cell, 0.0).rgb;
    }
  }
  let c = id.y * ${GRAY_W}u + id.x;
  let g = dot(sum / f32(n.x * n.y), vec3f(0.299, 0.587, 0.114));
  diff[c] = abs(g - gray[c]);
  gray[c] = g;
}
@compute @workgroup_size(256)
fn decide(@builtin(local_invocation_index) t: u32) {
  var s = 0.0;
  for (var c = t; c < ${GRAY_W * GRAY_H}u; c += 256u) { s += diff[c]; }
  part[t] = s;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (t < k) { part[t] += part[t + k]; }
    workgroupBarrier();
  }
  if (t == 0u) { keep[0] = select(1.0, 0.0, part[0] / ${GRAY_W * GRAY_H}.0 > ${SCENE_CHANGE}); }
}`;

// The person probability stretched to the frame the way upsample() does, so draw() and segment() agree.
const compositeShader = (size) => /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> person: array<f32>;
@group(0) @binding(2) var<uniform> background: vec4f;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
fn at(p: vec2u) -> f32 { return person[p.y * ${size}u + p.x]; }
@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let f = clamp(pos.xy * ${size}.0 / vec2f(textureDimensions(frame)) - 0.5, vec2f(0.0), vec2f(${size - 1}.0));
  let a = vec2u(f);
  let b = min(a + 1u, vec2u(${size - 1}u));
  let t = f - vec2f(a);
  let p = mix(mix(at(a), at(vec2u(b.x, a.y)), t.x), mix(at(vec2u(a.x, b.y)), at(b), t.x), t.y);
  return vec4f(mix(background.rgb, textureLoad(frame, vec2u(pos.xy), 0).rgb, p), 1.0);
}`;

// The two models' inputs differ, and the wrong one would return a wrong mask without an error.
function inputShape(model, video) {
  const { shape } = model.getInputDetails()[0];
  if (shape[3] !== (video ? 4 : 3)) throw new Error(`kirinuki: this model needs video: ${!video}.`);
  return shape;
}

async function gpuBackend(canvas, { modelUrl, litertWasmUrl, background, video }) {
  if (!navigator.gpu) throw new Error("kirinuki: this browser has no WebGPU.");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("kirinuki: WebGPU found no GPU adapter.");
  const device = await adapter.requestDevice({ requiredFeatures: adapter.features.has("shader-f16") ? ["shader-f16"] : [] });
  let environment, model, input;
  const release = () => {
    input?.delete();
    model?.delete();
    environment?.delete();
    device.destroy();
  };
  try {
    await loadRuntime(litertWasmUrl);
    environment = await Environment.create({ webGpuDevice: device });
    model = await loadAndCompile(modelUrl, { accelerator: "webgpu", environment });
    const [, size, , channels] = inputShape(model, video);
    const bytes = size * size * 4;
    const pixels = device.createBuffer({ size: bytes * channels, usage: GPUBufferUsage.STORAGE });
    const mask = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const backgroundBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(backgroundBuf, 0, new Float32Array([...background, 1]));
    input = new Tensor(pixels, [1, size, size, channels], "float32", environment);
    const resize = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: resizeShader(size, video) }) } });
    let cells, decide, grayBuf, diffBuf, keepBuf;
    if (video) {
      grayBuf = device.createBuffer({ size: GRAY_W * GRAY_H * 4, usage: GPUBufferUsage.STORAGE });
      diffBuf = device.createBuffer({ size: GRAY_W * GRAY_H * 4, usage: GPUBufferUsage.STORAGE });
      keepBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE });
      const module = device.createShaderModule({ code: changeShader });
      const layout = device.createBindGroupLayout({
        entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, texture: {} }, { binding: 1, visibility: GPUShaderStage.COMPUTE, sampler: {} },
          ...[2, 3, 4].map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }))],
      });
      const pipeline = (entryPoint) => device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint },
      });
      [cells, decide] = [pipeline("cells"), pipeline("decide")];
    }
    const format = navigator.gpu.getPreferredCanvasFormat();
    const module = device.createShaderModule({ code: compositeShader(size) });
    const composite = device.createRenderPipeline({
      layout: "auto", vertex: { module }, fragment: { module, targets: [{ format }] }, primitive: { topology: "triangle-list" },
    });
    // The canvas takes its WebGPU context last: once a canvas has one kind of context it gives no other, and a failed start
    // must leave it free for the CPU backend's 2D context.
    const context = canvas.getContext("webgpu");
    context.configure({ device, format, alphaMode: "opaque" });

    let frame, resizeGroup, compositeGroup, changeGroup;
    function upload(source) {
      const [width, height] = sizeOf(source);
      if (!frame) {
        frame = device.createTexture({
          size: [width, height], format: "rgba8unorm",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        const view = frame.createView();
        const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
        resizeGroup = device.createBindGroup({
          layout: resize.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: view }, { binding: 1, resource: sampler }, { binding: 2, resource: { buffer: pixels } },
            ...(video ? [{ binding: 3, resource: { buffer: mask } }, { binding: 4, resource: { buffer: keepBuf } }] : [])],
        });
        if (video) {
          changeGroup = device.createBindGroup({
            layout: cells.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: view }, { binding: 1, resource: sampler }, { binding: 2, resource: { buffer: grayBuf } },
              { binding: 3, resource: { buffer: diffBuf } }, { binding: 4, resource: { buffer: keepBuf } }],
          });
        }
        compositeGroup = device.createBindGroup({
          layout: composite.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: view }, { binding: 1, resource: { buffer: mask } }, { binding: 2, resource: { buffer: backgroundBuf } }],
        });
      }
      device.queue.copyExternalImageToTexture({ source }, { texture: frame }, [width, height]);
    }

    // Leaves the person probability of `source` in `mask`, and calls `then` with an encoder that runs after the copy.
    async function infer(source, then) {
      upload(source);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      if (video) {
        pass.setPipeline(cells);
        pass.setBindGroup(0, changeGroup);
        pass.dispatchWorkgroups(Math.ceil(GRAY_W / 8), Math.ceil(GRAY_H / 8));
        pass.setPipeline(decide);
        pass.dispatchWorkgroups(1);
      }
      pass.setPipeline(resize);
      pass.setBindGroup(0, resizeGroup);
      pass.dispatchWorkgroups(Math.ceil(size / 8), Math.ceil(size / 8));
      pass.end();
      device.queue.submit([enc.finish()]);
      const [out] = await model.run(input);
      const after = device.createCommandEncoder();
      after.copyBufferToBuffer(out.toGpuBuffer(), 0, mask, 0, bytes);
      then(after);
      device.queue.submit([after.finish()]);
      out.delete();
    }

    return {
      async person(source) {
        await infer(source, (enc) => enc.copyBufferToBuffer(mask, 0, readback, 0, bytes));
        await readback.mapAsync(GPUMapMode.READ);
        const small = new Float32Array(readback.getMappedRange()).slice();
        readback.unmap();
        return upsample(small, size, canvas.width, canvas.height);
      },
      draw: (source) => infer(source, (enc) => {
        const pass = enc.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store" }] });
        pass.setPipeline(composite);
        pass.setBindGroup(0, compositeGroup);
        pass.draw(3);
        pass.end();
      }),
      close: release,
    };
  } catch (e) {
    release();
    throw e;
  }
}

// Bilinear, pixel centers aligned: the model's size x size output stretched to w x h.
function upsample(small, size, w, h) {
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

async function cpuBackend(canvas, { modelUrl, litertWasmUrl, background, video }) {
  await loadRuntime(litertWasmUrl);
  const model = await loadAndCompile(modelUrl, { accelerator: "wasm" });
  const [, size, , channels] = inputShape(model, video);
  const small = Object.assign(document.createElement("canvas"), { width: size, height: size })
    .getContext("2d", { willReadFrequently: true });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("kirinuki: the output canvas already has a context of another kind.");
  const input = new Float32Array(size * size * channels);
  const bg = background.map((c) => c * 255);
  const last = new Float32Array(size * size);
  const gray = new Float32Array(GRAY_W * GRAY_H);

  // The model takes RGB in [0, 1] and ends in a logistic, so its one channel is the person probability.
  async function person(source) {
    small.drawImage(source, 0, 0, size, size);
    const px = small.getImageData(0, 0, size, size).data;
    for (let i = 0, j = 0; i < px.length; i += 4, j += channels) {
      input[j] = px[i] / 255;
      input[j + 1] = px[i + 1] / 255;
      input[j + 2] = px[i + 2] / 255;
    }
    if (video) {
      if (changed(input, size, gray)) last.fill(0);
      for (let i = 0; i < last.length; i++) input[i * 4 + 3] = last[i];
    }
    const tensor = new Tensor(input, [1, size, size, channels]);
    const [out] = await model.run(tensor);
    tensor.delete();
    const probability = out.toTypedArray();
    last.set(probability);
    const result = upsample(probability, size, canvas.width, canvas.height);
    out.delete();
    return result;
  }

  async function draw(source) {
    const p = await person(source);
    const { width, height } = canvas;
    ctx.drawImage(source, 0, 0, width, height);
    const image = ctx.getImageData(0, 0, width, height);
    const px = image.data;
    for (let i = 0, o = 0; i < p.length; i++, o += 4) {
      const q = 1 - p[i];
      px[o] = bg[0] * q + px[o] * p[i];
      px[o + 1] = bg[1] * q + px[o + 1] * p[i];
      px[o + 2] = bg[2] * q + px[o + 2] * p[i];
    }
    ctx.putImageData(image, 0, 0);
  }

  return { person, draw, close: () => model.delete() };
}

// The CPU twin of changeShader, on the size x size x 4 input instead of the frame: true when the frame changed by more than
// SCENE_CHANGE from the one `gray` holds, which it then replaces.
function changed(input, size, gray) {
  const cw = size / GRAY_W, ch = size / GRAY_H;
  let diff = 0;
  for (let c = 0; c < gray.length; c++) {
    const x0 = Math.floor((c % GRAY_W) * cw), x1 = Math.floor((c % GRAY_W + 1) * cw);
    const y0 = Math.floor(Math.floor(c / GRAY_W) * ch), y1 = Math.floor((Math.floor(c / GRAY_W) + 1) * ch);
    let sum = 0;
    for (let y = y0; y < y1; y++) {
      for (let o = (y * size + x0) * 4, e = (y * size + x1) * 4; o < e; o += 4) sum += 0.299 * input[o] + 0.587 * input[o + 1] + 0.114 * input[o + 2];
    }
    const g = sum / ((x1 - x0) * (y1 - y0));
    diff += Math.abs(g - gray[c]);
    gray[c] = g;
  }
  return diff / gray.length > SCENE_CHANGE;
}

const BACKENDS = { gpu: gpuBackend, cpu: cpuBackend };

export async function createKirinuki(canvas, options = {}) {
  const settings = { ...DEFAULTS, ...options };
  const name = settings.video ? "kirinuki-video" : "kirinuki";
  settings.modelUrl ??= new URL(`./${name}.tflite`, import.meta.url).href;
  const auto = settings.backend === "auto";
  let backend = auto ? (navigator.gpu ? "gpu" : "cpu") : settings.backend;
  if (!BACKENDS[backend]) throw new Error(`kirinuki: backend must be "auto", "gpu" or "cpu", not ${JSON.stringify(settings.backend)}.`);
  let impl;
  try {
    impl = await BACKENDS[backend](canvas, settings);
  } catch (e) {
    // A browser can expose navigator.gpu and still find no adapter, or fail to compile the model for it.
    if (!auto || backend !== "gpu") throw e;
    console.warn("kirinuki: the GPU backend failed to start, so auto falls back to the CPU backend.", e);
    backend = "cpu";
    impl = await cpuBackend(canvas, settings);
  }
  let width, height, closed = false, last = Promise.resolve();

  // The GPU backend reuses its buffers for every frame, so a call starts only after the one before it ends.
  function serial(source, work) {
    const run = last.then(() => {
      checkSize(source);
      return work(source);
    });
    last = run.catch(() => {});
    return run;
  }

  function checkSize(source) {
    const [w, h] = sizeOf(source);
    if (!(w > 0 && h > 0)) throw new Error("kirinuki: the source has no size yet; wait for the video's loadedmetadata.");
    if (width === undefined) {
      [width, height] = [w, h];
      Object.assign(canvas, { width, height });
    } else if (w !== width || h !== height) {
      throw new Error(`kirinuki: the source changed size from ${width}x${height} to ${w}x${h}; create a new instance.`);
    }
  }

  return {
    backend,
    async segment(source) {
      const person = await serial(source, impl.person);
      return { width, height, person };
    },
    async draw(source) {
      await serial(source, impl.draw);
    },
    // Waits for the call in flight, which still uses the model.
    close() {
      last = last.then(() => {
        if (!closed) impl.close();
        closed = true;
      });
      return last;
    },
  };
}
