import { loadAndCompile as compile } from "./vendor/litertjs/core/dist/index.js";

export * from "./vendor/litertjs/core/dist/index.js";

// The model compiles for WebGPU after the package has its GPU device, the last step that can fail before the canvas is used.
export async function loadAndCompile(model, options) {
  if (options?.accelerator === "webgpu") throw new Error("simulated GPU start failure");
  return compile(model, options);
}
