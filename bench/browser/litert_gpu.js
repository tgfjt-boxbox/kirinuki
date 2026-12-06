import { Tensor } from "./vendor/litertjs/core/dist/index.js";
import { SIZE, modelKind } from "./litert_core.js";

const preprocessShader = (kind, area) => /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> rgb: array<f32>;
@group(0) @binding(3) var<uniform> box: vec4f;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${SIZE}u || id.y >= ${SIZE}u) { return; }
  let cell = box.zw / ${SIZE}.0;
  let n = ${area ? "max(vec2u(1u), vec2u(ceil(cell * vec2f(textureDimensions(frame)))))" : "vec2u(1u)"};
  var sum = vec3f(0.0);
  for (var j = 0u; j < n.y; j++) {
    for (var i = 0u; i < n.x; i++) {
      let uv = box.xy + (vec2f(id.xy) + (vec2f(f32(i), f32(j)) + 0.5) / vec2f(n)) * cell;
      sum += textureSampleLevel(frame, smp, uv, 0.0).rgb;
    }
  }
  let c = sum / f32(n.x * n.y) * ${kind.scale.toFixed(1)} + ${kind.offset.toFixed(1)};
  let o = (id.y * ${SIZE}u + id.x) * 3u;
  rgb[o] = c.r;
  rgb[o + 1u] = c.g;
  rgb[o + 2u] = c.b;
}`;

const backgroundShader = (kind, skin) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> out: array<f32>;
@group(0) @binding(1) var<storage, read_write> bg: array<f32>;
${skin ? "@group(0) @binding(2) var<storage, read_write> skin: array<f32>;" : ""}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= ${SIZE * SIZE}u) { return; }
  ${kind.wgsl}
  ${skin ? kind.skinWgsl : ""}
}`;

export const FULL_FRAME = [0, 0, 1, 1];

// Runs resize to SIZE×SIZE, the input mapping, inference and the background probability (modelKind) on the GPU, and reads back only the background channel.
// box = [x, y, width, height] in normalized frame coordinates selects the region that is resized to the model input.
// area averages an n×n grid of bilinear taps over each output pixel's footprint (areaResize in litert_core.js); otherwise
// each output pixel is one bilinear tap.
// The result is written into `out` (default: one array that every call overwrites). With skin, the body-skin map
// (1 body skin, 2 face skin, 0 otherwise) is computed too and copied into `skinOut` when a call passes one; multiclass only.
export function gpuSegmenter(device, model, environment, { area = false, skin = false } = {}) {
  const kind = modelKind(model);
  if (skin && !kind.skinWgsl) throw new Error(`${kind.name} has no skin channel`);
  const planes = skin ? 2 : 1;
  const rgb = device.createBuffer({ size: SIZE * SIZE * 3 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const bg = device.createBuffer({ size: SIZE * SIZE * 4 * planes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readback = device.createBuffer({ size: SIZE * SIZE * 4 * planes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const boxBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  const prePipe = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: preprocessShader(kind, area) }), entryPoint: "main" } });
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  let frameTex, preGroup;
  const frameTexture = (width, height) => {
    if (frameTex?.width === width && frameTex?.height === height) return;
    frameTex?.destroy();
    frameTex = device.createTexture({
      size: [width, height], format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    preGroup = device.createBindGroup({
      layout: prePipe.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: frameTex.createView() }, { binding: 1, resource: sampler }, { binding: 2, resource: { buffer: rgb } },
        { binding: 3, resource: { buffer: boxBuf } }],
    });
  };
  const smPipe = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: backgroundShader(kind, skin) }), entryPoint: "main" } });
  const smGroups = new WeakMap();
  const smGroup = (logits) => {
    if (!smGroups.has(logits))
      smGroups.set(logits, device.createBindGroup({
        layout: smPipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: logits } }, { binding: 1, resource: { buffer: bg, size: SIZE * SIZE * 4 } },
          ...(skin ? [{ binding: 2, resource: { buffer: bg, offset: SIZE * SIZE * 4, size: SIZE * SIZE * 4 } }] : [])],
      }));
    return smGroups.get(logits);
  };
  const input = new Tensor(rgb, [1, SIZE, SIZE, 3], "float32", environment);
  const shared = new Float32Array(SIZE * SIZE);

  return async (source, box = FULL_FRAME, out = shared, upload = true, skinOut = null) => {
    if (upload) {
      const width = source.naturalWidth ?? source.width, height = source.naturalHeight ?? source.height;
      frameTexture(width, height);
      device.queue.copyExternalImageToTexture({ source }, { texture: frameTex }, [width, height]);
    }
    device.queue.writeBuffer(boxBuf, 0, new Float32Array(box));
    let enc = device.createCommandEncoder();
    let pass = enc.beginComputePass();
    pass.setPipeline(prePipe);
    pass.setBindGroup(0, preGroup);
    pass.dispatchWorkgroups(SIZE / 8, SIZE / 8);
    pass.end();
    device.queue.submit([enc.finish()]);

    const [res] = await model.run(input);
    const logits = res.toGpuBuffer();
    enc = device.createCommandEncoder();
    pass = enc.beginComputePass();
    pass.setPipeline(smPipe);
    pass.setBindGroup(0, smGroup(logits));
    pass.dispatchWorkgroups(SIZE * SIZE / 64);
    pass.end();
    const bytes = SIZE * SIZE * 4 * (skinOut ? 2 : 1);
    enc.copyBufferToBuffer(bg, 0, readback, 0, bytes);
    device.queue.submit([enc.finish()]);
    await readback.mapAsync(GPUMapMode.READ, 0, bytes);
    const planesOut = new Float32Array(readback.getMappedRange(0, bytes));
    out.set(planesOut.subarray(0, SIZE * SIZE));
    skinOut?.set(planesOut.subarray(SIZE * SIZE));
    readback.unmap();
    res.delete();
    return out;
  };
}

// Box around the person (background < 0.5) in a SIZE×SIZE background mask, padded by `margin` of its size on each side and widened
// to the frame's aspect ratio (equal normalized width and height). Returns null when there is no person or the box covers more
// than `maxArea` of the frame, in which case a second pass would add nothing.
export function zoomBox(bg, { margin = 0.1, maxArea = 0.95 } = {}) {
  let x0 = SIZE, y0 = SIZE, x1 = -1, y1 = -1;
  for (let y = 0; y < SIZE; y++)
    for (let x = 0; x < SIZE; x++)
      if (bg[y * SIZE + x] < 0.5) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
  if (x1 < 0) return null;
  let l = x0 / SIZE, r = (x1 + 1) / SIZE, t = y0 / SIZE, b = (y1 + 1) / SIZE;
  const mx = margin * (r - l), my = margin * (b - t);
  l = Math.max(0, l - mx); r = Math.min(1, r + mx); t = Math.max(0, t - my); b = Math.min(1, b + my);
  const side = Math.min(1, Math.max(r - l, b - t));
  if (side * side > maxArea) return null;
  const cx = Math.min(Math.max((l + r) / 2, side / 2), 1 - side / 2), cy = Math.min(Math.max((t + b) / 2, side / 2), 1 - side / 2);
  return [cx - side / 2, cy - side / 2, side, side];
}

// Two passes: the whole frame, then the box around the person at full model resolution. The mask is
// min(first, second) inside the box (max of the person probability), the first pass outside it; see zoomedAt.
// boxEma < 1 blends each box with the previous frame's (weight boxEma on the new one) so a jumping box does not flicker on
// video; a frame without a box drops the history. The default keeps no history, so stills are independent.
export function gpuZoomSegmenter(device, model, environment, { boxEma = 1, area = false, ...options } = {}) {
  const segment = gpuSegmenter(device, model, environment, { area });
  const first = new Float32Array(SIZE * SIZE), second = new Float32Array(SIZE * SIZE);
  let prev = null;
  return async (source) => {
    await segment(source, FULL_FRAME, first);
    let box = zoomBox(first, options);
    if (box && prev) box = box.map((v, i) => boxEma * v + (1 - boxEma) * prev[i]);
    prev = box;
    if (!box) return { first, second: null, box: null };
    await segment(source, box, second, false);
    return { first, second, box };
  };
}

const bilinear = (m, u, v) => {
  const fx = Math.min(SIZE - 1, Math.max(0, u * SIZE - 0.5)), fy = Math.min(SIZE - 1, Math.max(0, v * SIZE - 0.5));
  const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(SIZE - 1, x0 + 1), y1 = Math.min(SIZE - 1, y0 + 1), wx = fx - x0, wy = fy - y0;
  return (m[y0 * SIZE + x0] * (1 - wx) + m[y0 * SIZE + x1] * wx) * (1 - wy) + (m[y1 * SIZE + x0] * (1 - wx) + m[y1 * SIZE + x1] * wx) * wy;
};

// Background probability at normalized frame coordinates (u, v) of a gpuZoomSegmenter result; the compositor shader does the same.
export function zoomedAt({ first, second, box }, u, v) {
  const a = bilinear(first, u, v);
  if (!box) return a;
  const su = (u - box[0]) / box[2], sv = (v - box[1]) / box[3];
  if (su < 0 || su > 1 || sv < 0 || sv > 1) return a;
  return Math.min(a, bilinear(second, su, sv));
}

// Background probability at (u, v) of a gpuHandZoomSegmenter result, each hand mask blended in over feather = [fx, fy]
// reciprocal widths in normalized coordinates after taking the smaller background of the two passes (6fm in
// bench/hand_zoom.py, #194); the compositor shader in litert.js does the same.
export function handZoomedAt({ first, hands }, u, v, [fx, fy]) {
  const bg = bilinear(first, u, v);
  let num = 0, den = 0;
  for (const { box: [x, y, w, h], mask } of hands) {
    const su = (u - x) / w, sv = (v - y) / h;
    if (su < 0 || su > 1 || sv < 0 || sv > 1) continue;
    const wgt = Math.min(1, Math.max(0, Math.min((u - x) * fx, (x + w - u) * fx, (v - y) * fy, (y + h - v) * fy)));
    num += wgt * bilinear(mask, su, sv);
    den += wgt;
  }
  if (den === 0) return bg;
  const a = Math.min(den, 1);
  return a * Math.min(num / den, bg) + (1 - a) * bg;
}

const MIN_SIDE = 8;
const SKIN_GRID = 4;
const SKIN_MIN_SHARE = 0.002;

// Square of side k times max(extentX, extentY), at most cap, around (cx, cy), all in frame pixels, clipped to the frame, as
// [x, y, width, height] in normalized frame coordinates (the square of bench/hand_zoom.py); null when a side is below MIN_SIDE.
// fit shrinks the side to the frame's shorter side and moves the centre inward, so the square is never clipped (#165).
function square(cx, cy, extentX, extentY, width, height, k, cap = Infinity, fit = false) {
  let r = Math.min(Math.max(extentX, extentY) * k, cap) / 2;
  if (fit) {
    r = Math.min(r, width / 2, height / 2);
    cx = Math.min(Math.max(cx, r), width - r);
    cy = Math.min(Math.max(cy, r), height - r);
  }
  const x0 = Math.trunc(Math.max(0, cx - r)), y0 = Math.trunc(Math.max(0, cy - r));
  const x1 = Math.trunc(Math.min(width, cx + r)), y1 = Math.trunc(Math.min(height, cy + r));
  return x1 - x0 >= MIN_SIDE && y1 - y0 >= MIN_SIDE ? [x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height] : null;
}

// One square per hand around its landmark box, kept inside the frame (K written 6f in bench/hand_zoom.py). `hands` are
// HandLandmarker landmarks. A clipped square is a rectangle the second pass stretches; K = 6 overflowed in 86% of HaGRID frames.
export function handBoxes(hands, width, height, k) {
  return hands.map((lm) => {
    const xs = lm.map((p) => p.x * width), ys = lm.map((p) => p.y * height);
    const [ax, bx, ay, by] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    return square((ax + bx) / 2, (ay + by) / 2, bx - ax, by - ay, width, height, k, Infinity, true);
  }).filter(Boolean);
}

// One square per body-skin blob (4-connected on every SKIN_GRID-th cell of the SIZE×SIZE skin map), largest first, for the
// blobs that cover at least SKIN_MIN_SHARE of the grid and touch no face skin. A blob touching the face is the neck or chest;
// dropping it halves the boxes. The side is capped at the frame's shorter side, so a centred box is not clipped to a
// rectangle that the second pass would stretch; a box near an edge still is (#161).
export function skinBoxes(skin, width, height, k, count = 2) {
  const n = SIZE / SKIN_GRID, seen = new Uint8Array(n * n), stack = [], blobs = [];
  const cell = (x, y) => skin[y * SKIN_GRID * SIZE + x * SKIN_GRID], on = (x, y) => cell(x, y) === 1;
  for (let start = 0; start < n * n; start++) {
    if (seen[start] || !on(start % n, Math.floor(start / n))) continue;
    let area = 0, ax = n, bx = -1, ay = n, by = -1, face = false;
    seen[start] = 1;
    stack.push(start);
    while (stack.length) {
      const c = stack.pop(), x = c % n, y = (c - x) / n;
      area++;
      ax = Math.min(ax, x); bx = Math.max(bx, x); ay = Math.min(ay, y); by = Math.max(by, y);
      for (const [u, v] of [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]]) {
        if (u < 0 || u >= n || v < 0 || v >= n) continue;
        face ||= cell(u, v) === 2;
        if (!seen[v * n + u] && on(u, v)) { seen[v * n + u] = 1; stack.push(v * n + u); }
      }
    }
    if (!face && area >= SKIN_MIN_SHARE * n * n) blobs.push({ area, ax, bx: bx + 1, ay, by: by + 1 });
  }
  const sx = width / n, sy = height / n;
  return blobs.sort((a, b) => b.area - a.area).slice(0, count)
    .map((b) => square((b.ax + b.bx) / 2 * sx, (b.ay + b.by) / 2 * sy, (b.bx - b.ax) * sx, (b.by - b.ay) * sy, width, height, k, Math.min(width, height)))
    .filter(Boolean);
}

// The whole frame, then one more pass on each hand's square; the compositor pastes each hand mask back with a feathered
// edge. findBoxes(source, skin) returns the squares; skin is the first pass's body-skin map when the skin option is set.
// detectEvery > 1 reuses the boxes of the last search; zoomEvery > 1 reuses the last hand masks with their own boxes,
// unless the number of hands changed.
export function gpuHandZoomSegmenter(device, model, environment, findBoxes, { area = false, skin = false, detectEvery = 1, zoomEvery = 1 } = {}) {
  const segment = gpuSegmenter(device, model, environment, { area, skin });
  const first = new Float32Array(SIZE * SIZE), skinMap = skin ? new Float32Array(SIZE * SIZE) : null;
  const masks = [new Float32Array(SIZE * SIZE), new Float32Array(SIZE * SIZE)];
  let frame = 0, boxes = [], hands = [];
  return async (source) => {
    const search = frame % detectEvery === 0;
    await segment(source, FULL_FRAME, first, true, search ? skinMap : null);
    if (search) boxes = findBoxes(source, skinMap).slice(0, masks.length);
    if (frame % zoomEvery === 0 || hands.length !== boxes.length) {
      for (let i = 0; i < boxes.length; i++) await segment(source, boxes[i], masks[i], false);
      hands = boxes.map((box, i) => ({ box, mask: masks[i] }));
    }
    frame++;
    return { first, second: null, box: null, hands };
  };
}
