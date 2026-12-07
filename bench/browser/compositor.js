import { SIZE } from "./litert_core.js";

const BACKGROUND = [0, 1, 0];
const FEATHER = 8;

export function compositor(gl) {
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
