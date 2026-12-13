import { createKirinuki } from "@tgfjt-boxbox/kirinuki";

const options = { tasksVisionWasmUrl: "/bench/browser/vendor/package/wasm", litertWasmUrl: "/bench/browser/vendor/litertjs/core/wasm/" };
const frame = Object.assign(document.createElement("canvas"), { width: 64, height: 48 });
frame.getContext("2d").fillRect(0, 0, 64, 48);

// A black frame has no person, so a drawn output is the green background all over.
async function autoDraws() {
  const canvas = document.createElement("canvas");
  try {
    const kirinuki = await createKirinuki(canvas, { ...options, backend: "auto" });
    await kirinuki.draw(frame);
    const probe = Object.assign(document.createElement("canvas"), { width: 64, height: 48 }).getContext("2d");
    probe.drawImage(canvas, 0, 0);
    const [r, g, b] = probe.getImageData(32, 24, 1, 1).data;
    kirinuki.close();
    return `${kirinuki.backend} rgb=${r},${g},${b}`;
  } catch (e) {
    return `error ${e.message}`;
  }
}

const result = { auto: await autoDraws() };
document.body.append("RESULT " + JSON.stringify(result));
await fetch("/result", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(result) }).catch(() => {});
