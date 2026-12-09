import { FilesetResolver, ImageSegmenter } from "@mediapipe/tasks-vision";

const DEFAULTS = {
  modelUrl: new URL("./sg_gs384_s0.tflite", import.meta.url).href,
  tasksVisionWasmUrl: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm",
  background: [0, 1, 0],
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

export async function createKirinuki(canvas, options = {}) {
  const { modelUrl, tasksVisionWasmUrl, background } = { ...DEFAULTS, ...options };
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
  let width, height, timestamp = 0;

  // The masks live only inside segmentForVideo's callback, so `use` reads what it needs there.
  function run(source, use) {
    const [w, h] = sizeOf(source);
    if (!(w > 0 && h > 0)) throw new Error("kirinuki: the source has no size yet; wait for the video's loadedmetadata.");
    if (width === undefined) {
      [width, height] = [w, h];
      Object.assign(canvas, { width, height });
    } else if (w !== width || h !== height) {
      throw new Error(`kirinuki: the source changed size from ${width}x${height} to ${w}x${h}; create a new instance.`);
    }
    // segmentForVideo rejects a timestamp that is not larger than the last one.
    timestamp = Math.max(performance.now(), timestamp + 1);
    let out;
    segmenter.segmentForVideo(source, timestamp, (result) => { out = use(source, result.confidenceMasks[0]); });
    return out;
  }

  return {
    async segment(source) {
      return run(source, (_, mask) => ({ width: mask.width, height: mask.height, person: mask.getAsFloat32Array().slice() }));
    },
    async draw(source) {
      run(source, (src, mask) => composite(src, mask.getAsWebGLTexture()));
    },
    close() {
      segmenter.close();
    },
  };
}
