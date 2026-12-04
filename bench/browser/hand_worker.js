// HandLandmarker off the main thread (#171). The page posts { bitmap, ts } and gets { landmarks } or { error } back.
import { FilesetResolver, HandLandmarker } from "./vendor/package/vision_bundle.mjs";

// MediaPipe loads its wasm glue with importScripts, which module workers do not allow; load it with a synchronous fetch.
self.importScripts = (...urls) => {
  for (const url of urls) {
    const x = new XMLHttpRequest();
    x.open("GET", url, false);
    x.send();
    (0, eval)(`${x.responseText}\n//# sourceURL=${url}`);
  }
};

const fileset = await FilesetResolver.forVisionTasks("./vendor/package/wasm");
const landmarker = await HandLandmarker.createFromOptions(fileset, {
  baseOptions: { modelAssetPath: "../../models/hand_landmarker.task", delegate: "GPU" }, runningMode: "VIDEO", numHands: 2,
});
onmessage = ({ data: { bitmap, ts } }) => {
  try {
    postMessage({ landmarks: landmarker.detectForVideo(bitmap, ts).landmarks });
  } catch (e) {
    postMessage({ error: String(e && e.stack || e) });
  } finally {
    bitmap.close();
  }
};
postMessage({ ready: true });
