# kirinuki

ブラウザの中で、カメラの映像から人を切り抜いて背景を置き換える。手と指も残す。
映像はブラウザの外へ送らない。モデルは 250 KB で、パッケージに入っている。WebGL2 が要り、GPU で推定する。

Replaces the background of a camera video in the browser, keeping hands and fingers. The video never leaves the browser. The 250 KB model ships in the package.

```js
import { createKirinuki } from "@tgfjt-boxbox/kirinuki";
const kirinuki = await createKirinuki(canvas);   // 出力先の canvas（WebGL2）
await kirinuki.draw(video);                      // 1フレームを切り抜いて canvas に描く
```

`draw` は `<video>`、`<canvas>`、`<img>`、`ImageBitmap` を受け取る。動画では `requestVideoFrameCallback` などで毎フレーム呼ぶ。
最初の `draw` で入力の大きさが決まり、出力の canvas もその大きさになる。途中で大きさが変わるとエラーになるので、作り直す。

ほかのメソッド:

- `segment(source)`: 合成せずに、入力と同じ大きさの人の確率（`{ width, height, person: Float32Array }`）を返す
- `close()`: モデルを解放する

## 中身

MediaPipe Tasks Vision の `ImageSegmenter`（GPU delegate）で、kirinuki のモデル `sg_gs384_s0.tflite` を動かす。
Google の selfie_segmenter と同じ形と容量のまま、入力を 384×384 にして微調整したもの。
Apple M5 Max の Chrome で、640×480 の1フレームが p50 9.8 ms（マスクの読み戻しまで）。測り方と精度は https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-09-bigger-input にある。

## wasm とモデルの取得元

モデルはパッケージの中のファイルを `import.meta.url` からの相対で読む。wasm は既定で jsDelivr から取得する。自分で配信するときは options で URL を渡す。

```js
const kirinuki = await createKirinuki(canvas, {
  modelUrl: "/models/sg_gs384_s0.tflite",
  tasksVisionWasmUrl: "/wasm/tasks-vision",  // @mediapipe/tasks-vision の wasm
  background: [0, 0, 1],                     // 置き換える背景の色（RGB、0〜1）。既定は緑
});
```

## ライセンス

このパッケージのコードは MIT License（[LICENSE](./LICENSE)）。
モデル `sg_gs384_s0.tflite` は CC BY-SA 4.0。依存の MediaPipe Tasks Vision と、モデルの初期値の selfie_segmenter は Apache License 2.0。出典は [NOTICE](./NOTICE) にある。
