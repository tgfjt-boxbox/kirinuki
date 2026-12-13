import { FilesetResolver, ImageSegmenter as MediaPipeSegmenter } from "./vendor/package/vision_bundle.mjs";

export { FilesetResolver };

// MediaPipe takes the canvas's WebGL2 context before its GPU start can fail, so the failure leaves the canvas with one.
export const ImageSegmenter = {
  async createFromOptions(fileset, options) {
    if (options.baseOptions.delegate !== "GPU") return MediaPipeSegmenter.createFromOptions(fileset, options);
    options.canvas.getContext("webgl2");
    throw new Error("simulated GPU start failure");
  },
};
