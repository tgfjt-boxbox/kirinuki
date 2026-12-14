import { loadLiteRt, loadAndCompile, Environment, Tensor } from "@litertjs/core";

const DEFAULTS = {
  modelUrl: new URL("./kirinuki.tflite", import.meta.url).href,
  litertWasmUrl: "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/",
  background: [0, 1, 0],
  backend: "auto",
};

const sizeOf = (source) => [
  source.videoWidth || source.naturalWidth || source.width,
  source.videoHeight || source.naturalHeight || source.height,
];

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
const resizeShader = (size) => /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> rgb: array<f32>;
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
  let o = (id.y * ${size}u + id.x) * 3u;
  let c = sum / f32(n.x * n.y);
  rgb[o] = c.r;
  rgb[o + 1u] = c.g;
  rgb[o + 2u] = c.b;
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

async function gpuBackend(canvas, { modelUrl, litertWasmUrl, background }) {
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
    const [, size] = model.getInputDetails()[0].shape;
    const bytes = size * size * 4;
    const rgb = device.createBuffer({ size: bytes * 3, usage: GPUBufferUsage.STORAGE });
    const mask = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const backgroundBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(backgroundBuf, 0, new Float32Array([...background, 1]));
    input = new Tensor(rgb, [1, size, size, 3], "float32", environment);
    const resize = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: resizeShader(size) }) } });
    const format = navigator.gpu.getPreferredCanvasFormat();
    const module = device.createShaderModule({ code: compositeShader(size) });
    const composite = device.createRenderPipeline({
      layout: "auto", vertex: { module }, fragment: { module, targets: [{ format }] }, primitive: { topology: "triangle-list" },
    });
    // The canvas takes its WebGPU context last: once a canvas has one kind of context it gives no other, and a failed start
    // must leave it free for the CPU backend's 2D context.
    const context = canvas.getContext("webgpu");
    context.configure({ device, format, alphaMode: "opaque" });

    let frame, resizeGroup, compositeGroup;
    function upload(source) {
      const [width, height] = sizeOf(source);
      if (!frame) {
        frame = device.createTexture({
          size: [width, height], format: "rgba8unorm",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        const view = frame.createView();
        resizeGroup = device.createBindGroup({
          layout: resize.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: view }, { binding: 1, resource: device.createSampler({ magFilter: "linear", minFilter: "linear" }) },
            { binding: 2, resource: { buffer: rgb } }],
        });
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

// For each of `size` outputs along an axis of `length` source pixels, the `taps` source indices and weights that
// resizeShader averages: n bilinear taps over the output pixel's footprint, clamped at the edges like a WebGPU sampler.
function footprint(length, size) {
  const n = Math.max(1, Math.ceil(length / size)), taps = 2 * n;
  const index = new Int32Array(size * taps), weight = new Float32Array(size * taps);
  for (let x = 0; x < size; x++)
    for (let i = 0; i < n; i++) {
      const t = ((x + (i + 0.5) / n) / size) * length - 0.5;
      const a = Math.floor(t), f = t - a, o = x * taps + 2 * i;
      index[o] = Math.min(Math.max(a, 0), length - 1);
      index[o + 1] = Math.min(Math.max(a + 1, 0), length - 1);
      weight[o] = (1 - f) / n;
      weight[o + 1] = f / n;
    }
  return { taps, index, weight };
}

async function cpuBackend(canvas, { modelUrl, litertWasmUrl, background }) {
  await loadRuntime(litertWasmUrl);
  const model = await loadAndCompile(modelUrl, { accelerator: "wasm" });
  const [, size] = model.getInputDetails()[0].shape;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("kirinuki: the output canvas already has a context of another kind.");
  const input = new Float32Array(size * size * 3);
  const bg = background.map((c) => c * 255);

  let columns, rows, rowPass;

  // The resize of resizeShader in two passes, rows first, so the CPU feeds the model what the GPU backend does. The frame
  // is read through the output canvas, and draw() blends into the same pixels.
  function resize(source) {
    const { width: w, height: h } = canvas;
    if (!columns) [columns, rows, rowPass] = [footprint(w, size), footprint(h, size), new Float32Array(h * size * 3)];
    ctx.drawImage(source, 0, 0, w, h);
    const image = ctx.getImageData(0, 0, w, h);
    const px = image.data;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < size; x++) {
        let r = 0, g = 0, b = 0;
        for (let t = x * columns.taps, end = t + columns.taps; t < end; t++) {
          const o = (y * w + columns.index[t]) * 4, wt = columns.weight[t];
          r += px[o] * wt;
          g += px[o + 1] * wt;
          b += px[o + 2] * wt;
        }
        const o = (y * size + x) * 3;
        rowPass[o] = r;
        rowPass[o + 1] = g;
        rowPass[o + 2] = b;
      }
    for (let y = 0; y < size; y++)
      for (let x = 0; x < size; x++) {
        let r = 0, g = 0, b = 0;
        for (let t = y * rows.taps, end = t + rows.taps; t < end; t++) {
          const o = (rows.index[t] * size + x) * 3, wt = rows.weight[t];
          r += rowPass[o] * wt;
          g += rowPass[o + 1] * wt;
          b += rowPass[o + 2] * wt;
        }
        const o = (y * size + x) * 3;
        input[o] = r / 255;
        input[o + 1] = g / 255;
        input[o + 2] = b / 255;
      }
    return image;
  }

  // The model takes RGB in [0, 1] and ends in a logistic, so its one channel is the person probability.
  async function infer(source) {
    const image = resize(source);
    const tensor = new Tensor(input, [1, size, size, 3]);
    const [out] = await model.run(tensor);
    tensor.delete();
    const person = upsample(out.toTypedArray(), size, canvas.width, canvas.height);
    out.delete();
    return { image, person };
  }

  async function draw(source) {
    const { image, person: p } = await infer(source);
    const px = image.data;
    for (let i = 0, o = 0; i < p.length; i++, o += 4) {
      const q = 1 - p[i];
      px[o] = bg[0] * q + px[o] * p[i];
      px[o + 1] = bg[1] * q + px[o + 1] * p[i];
      px[o + 2] = bg[2] * q + px[o + 2] * p[i];
    }
    ctx.putImageData(image, 0, 0);
  }

  return { person: async (source) => (await infer(source)).person, draw, close: () => model.delete() };
}

const BACKENDS = { gpu: gpuBackend, cpu: cpuBackend };

export async function createKirinuki(canvas, options = {}) {
  const settings = { ...DEFAULTS, ...options };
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
