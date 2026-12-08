# kirinuki

ブラウザの中で、カメラの映像から人を切り抜いて背景を置き換える。手と指も残す。
映像はブラウザの外へ送らない。WebGPU が要る（Chrome か Edge の新しい版）。

Replaces the background of a camera video in the browser, keeping hands and fingers. The video never leaves the browser. Requires WebGPU.

```js
import { createKirinuki } from "@tgfjt-boxbox/kirinuki";
const kirinuki = await createKirinuki(canvas);   // 出力先の canvas（WebGL2）
await kirinuki.draw(video);                      // 1フレームを切り抜いて canvas に描く
```

`draw` は `<video>`、`<canvas>`、`<img>`、`ImageBitmap` を受け取る。動画では `requestVideoFrameCallback` などで毎フレーム呼ぶ。
最初の `draw` で入力の大きさが決まり、出力の canvas もその大きさになる。途中で大きさが変わるとエラーになるので、作り直す。

ほかのメソッド:

- `segment(source)`: 合成せずに切り抜きの結果（256×256 の背景の確率と、手ごとの箱とマスク）を返す
- `close()`: モデルと手の検出器を解放する

## モデルと wasm の取得元

既定では、モデルを Google の storage から、wasm を jsDelivr から取得する。自分で配信するときは options で URL を渡す。

```js
const kirinuki = await createKirinuki(canvas, {
  modelUrl: "/models/selfie_multiclass_256x256.tflite",
  handModelUrl: "/models/hand_landmarker.task",
  litertWasmUrl: "/wasm/litertjs/",          // @litertjs/core の wasm/
  tasksVisionWasmUrl: "/wasm/tasks-vision",  // @mediapipe/tasks-vision の wasm
  device,                                    // 既存の GPUDevice を使うとき
});
```

## ライセンス

このパッケージのコードは MIT License（[LICENSE](./LICENSE)）。
モデル（selfie_multiclass_256x256、hand_landmarker）と依存の LiteRT.js、MediaPipe Tasks Vision は Apache License 2.0。取得元は [NOTICE](./NOTICE) にある。
