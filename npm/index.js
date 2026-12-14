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
// With `previous`, the model also reads its own last output through a 3x3 conv added to the RGB input (#273, #292).
const resizeShader = (size, previous) => /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> rgb: array<f32>;
${previous ? `@group(0) @binding(3) var<storage, read> last: array<f32>;
@group(0) @binding(4) var<storage, read> conv: array<f32, 30>;
@group(0) @binding(5) var<storage, read> keep: array<f32, 1>;` : ""}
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
  var c = sum / f32(n.x * n.y);
${previous ? `  var m = vec3f(0.0);
  for (var k = 0u; k < 9u; k++) {
    let q = vec2i(id.xy) + vec2i(i32(k % 3u), i32(k / 3u)) - 1;
    if (all(q >= vec2i(0)) && all(q < vec2i(${size}))) {
      m += last[u32(q.y) * ${size}u + u32(q.x)] * vec3f(conv[k], conv[9u + k], conv[18u + k]);
    }
  }
  c += 0.5 * (vec3f(conv[27], conv[28], conv[29]) + keep[0] * m);` : ""}
  rgb[o] = c.r;
  rgb[o + 1u] = c.g;
  rgb[o + 2u] = c.b;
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

async function gpuBackend(canvas, { modelUrl, litertWasmUrl, background, previous }) {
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
    const resize = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: resizeShader(size, previous) }) } });
    let convBuf, cells, decide, grayBuf, diffBuf, keepBuf;
    if (previous) {
      convBuf = device.createBuffer({ size: 30 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(convBuf, 0, convParams(previous));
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
          entries: [{ binding: 0, resource: view }, { binding: 1, resource: sampler }, { binding: 2, resource: { buffer: rgb } },
            ...(previous ? [{ binding: 3, resource: { buffer: mask } }, { binding: 4, resource: { buffer: convBuf } },
              { binding: 5, resource: { buffer: keepBuf } }] : [])],
        });
        if (previous) {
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
      if (previous) {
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

// The video model's `prev` conv (train/tflite_export.py writes it as JSON) as one array: weight (channel, row, column),
// then bias. The model saw its RGB input in [-1, 1], where the conv's output is added; the tflite takes [0, 1], so the
// backends halve it.
function convParams({ weight, bias }) {
  if (weight?.length !== 27 || bias?.length !== 3) throw new Error("kirinuki: the previous-mask conv needs a 27-number weight and a 3-number bias.");
  return new Float32Array([...weight, ...bias]);
}

async function cpuBackend(canvas, { modelUrl, litertWasmUrl, background, previous }) {
  await loadRuntime(litertWasmUrl);
  const model = await loadAndCompile(modelUrl, { accelerator: "wasm" });
  const [, size] = model.getInputDetails()[0].shape;
  const small = Object.assign(document.createElement("canvas"), { width: size, height: size })
    .getContext("2d", { willReadFrequently: true });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("kirinuki: the output canvas already has a context of another kind.");
  const input = new Float32Array(size * size * 3);
  const bg = background.map((c) => c * 255);
  const conv = previous && convParams(previous);
  const last = new Float32Array(size * size);
  const padded = new Float32Array((size + 2) * (size + 2));
  const gray = new Float32Array(GRAY_W * GRAY_H);

  // The model takes RGB in [0, 1] and ends in a logistic, so its one channel is the person probability.
  async function person(source) {
    small.drawImage(source, 0, 0, size, size);
    const px = small.getImageData(0, 0, size, size).data;
    for (let i = 0, j = 0; i < px.length; i += 4, j += 3) {
      input[j] = px[i] / 255;
      input[j + 1] = px[i + 1] / 255;
      input[j + 2] = px[i + 2] / 255;
    }
    if (conv) {
      if (changed(input, size, gray)) last.fill(0);
      addPrevious(input, last, size, conv, padded);
    }
    const tensor = new Tensor(input, [1, size, size, 3]);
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

// The CPU twin of changeShader, on the size x size input instead of the frame: true when the frame changed by more than
// SCENE_CHANGE from the one `gray` holds, which it then replaces.
function changed(input, size, gray) {
  const cw = size / GRAY_W, ch = size / GRAY_H;
  let diff = 0;
  for (let c = 0; c < gray.length; c++) {
    const x0 = Math.floor((c % GRAY_W) * cw), x1 = Math.floor((c % GRAY_W + 1) * cw);
    const y0 = Math.floor(Math.floor(c / GRAY_W) * ch), y1 = Math.floor((Math.floor(c / GRAY_W) + 1) * ch);
    let sum = 0;
    for (let y = y0; y < y1; y++) {
      for (let o = (y * size + x0) * 3, e = (y * size + x1) * 3; o < e; o += 3) sum += 0.299 * input[o] + 0.587 * input[o + 1] + 0.114 * input[o + 2];
    }
    const g = sum / ((x1 - x0) * (y1 - y0));
    diff += Math.abs(g - gray[c]);
    gray[c] = g;
  }
  return diff / gray.length > SCENE_CHANGE;
}

// The CPU twin of resizeShader's `previous` term: `last` is read through a zero border, as the conv pads.
function addPrevious(input, last, size, conv, padded) {
  const w = size + 2;
  for (let y = 0; y < size; y++) padded.set(last.subarray(y * size, (y + 1) * size), (y + 1) * w + 1);
  const [r0, r1, r2, r3, r4, r5, r6, r7, r8, g0, g1, g2, g3, g4, g5, g6, g7, g8, b0, b1, b2, b3, b4, b5, b6, b7, b8, rb, gb, bb] = conv;
  for (let y = 0; y < size; y++) {
    let o = y * size * 3, a = y * w, c = a + w, e = c + w;
    for (let x = 0; x < size; x++, o += 3, a++, c++, e++) {
      const m0 = padded[a], m1 = padded[a + 1], m2 = padded[a + 2];
      const m3 = padded[c], m4 = padded[c + 1], m5 = padded[c + 2];
      const m6 = padded[e], m7 = padded[e + 1], m8 = padded[e + 2];
      input[o] += 0.5 * (rb + r0 * m0 + r1 * m1 + r2 * m2 + r3 * m3 + r4 * m4 + r5 * m5 + r6 * m6 + r7 * m7 + r8 * m8);
      input[o + 1] += 0.5 * (gb + g0 * m0 + g1 * m1 + g2 * m2 + g3 * m3 + g4 * m4 + g5 * m5 + g6 * m6 + g7 * m7 + g8 * m8);
      input[o + 2] += 0.5 * (bb + b0 * m0 + b1 * m1 + b2 * m2 + b3 * m3 + b4 * m4 + b5 * m5 + b6 * m6 + b7 * m7 + b8 * m8);
    }
  }
}

const BACKENDS = { gpu: gpuBackend, cpu: cpuBackend };

export async function createKirinuki(canvas, options = {}) {
  const settings = { ...DEFAULTS, ...options };
  const name = settings.video ? "kirinuki-video" : "kirinuki";
  settings.modelUrl ??= new URL(`./${name}.tflite`, import.meta.url).href;
  if (settings.video) {
    const url = settings.previousUrl ?? new URL(`./${name}.json`, import.meta.url).href;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`kirinuki: fetching ${url} failed with HTTP ${res.status}.`);
    settings.previous = await res.json();
  } else {
    settings.previous = null;
  }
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
