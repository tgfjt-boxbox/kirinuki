import { createKirinuki } from "@tgfjt-boxbox/kirinuki";

// #cpu or #gpu forces the backend; no hash lets the package choose.
const BACKEND = location.hash.slice(1) || "auto";
const options = { tasksVisionWasmUrl: "/bench/browser/vendor/package/wasm", litertWasmUrl: "/bench/browser/vendor/litertjs/core/wasm/", backend: BACKEND };
const frame = Object.assign(document.createElement("canvas"), { width: 64, height: 48 });
frame.getContext("2d").fillRect(0, 0, 64, 48);

// A page makes a second instance when the camera changes size, so each one must start after the first.
async function instance() {
  try {
    const kirinuki = await createKirinuki(document.createElement("canvas"), options);
    await kirinuki.draw(frame);
    kirinuki.close();
    return `ok ${kirinuki.backend}`;
  } catch (e) {
    return `error ${e.message}`;
  }
}

const result = { first: await instance(), second: await instance() };
document.body.append("RESULT " + JSON.stringify(result));
await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(result) }).catch(() => {});
