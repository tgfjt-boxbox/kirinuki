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

## selfie_segmenter と同じ 250 KB で、指を残す

kirinuki は、MediaPipe の selfie_segmenter を置き換えるために作った。容量は同じ 250 KB で、selfie_segmenter より多くの指を残す。

| | selfie_segmenter | selfie_multiclass_256x256 | kirinuki |
| --- | --- | --- | --- |
| 容量 | 250 KB | 16.4 MB | 250 KB |
| 1フレームの処理時間（640×480、中央値） | 4.9 ms | 25.4 ms | 9.6 ms |
| ピースサインの指が残る割合 | 66% | 91% | **95%** |
| 人物の切り抜きの正確さ（EasyPortrait 4,000 枚） | 0.971 | **0.980** | 0.976 |
| 人物の切り抜きの正確さ（手がカメラにとても近い動画） | 0.963 | **0.983** | 0.979 |

切り抜きの正確さは IoU で測った。IoU は、モデルの切り抜きと正解が重なる割合を 0 から 1 で表す。1 は完全な一致。

- 指を残したいなら、kirinuki を使う。selfie_segmenter は、ピースサインの指を3本に1本の割合で消す。
- kirinuki の処理は、selfie_segmenter より1フレームあたり約 5 ms 遅い。95% のフレームは 13.4 ms 以内で、30 fps の1フレーム 33 ms の半分に収まる。
- 人物の切り抜きを一番正確にしたいなら、multiclass を使う。容量は kirinuki の約 66 倍で、処理時間は約 2.6 倍になる。
- 指が消えても困らず、5 ms の差も削りたいなら、selfie_segmenter のままでよい。

### 苦手な場面

両手をカメラのすぐ前で大きく開くと、kirinuki は手のひらの一部を背景にすることがある。この場面の正確さは 0.91 で、multiclass（0.97）より低い。手がとても近い動画は、1人が1つの部屋で撮った映像だけで測った。

### 測り方

処理時間と、手がとても近い動画での正確さは、`@mediapipe/tasks-vision` の `ImageSegmenter` を GPU で動かして測った。ピースサインの指と EasyPortrait での正確さは、Python で動かして測った。

- kirinuki の数字と測り方: https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-11-box-weight
- selfie_segmenter と multiclass の処理時間: https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-09-npm-model

## 中身

MediaPipe Tasks Vision の `ImageSegmenter`（GPU delegate）で、kirinuki のモデル `kirinuki.tflite` を動かす。
Google の selfie_segmenter と同じ形と容量のまま、入力を 384×384 にして微調整したもの。
入力を 384 にした理由と、学習の手順は https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-09-bigger-input にある（学習のデータは NOTICE）。

## wasm とモデルの取得元

モデルはパッケージの中のファイルを `import.meta.url` からの相対で読む。wasm は既定で jsDelivr から取得する。自分で配信するときは options で URL を渡す。

```js
const kirinuki = await createKirinuki(canvas, {
  modelUrl: "/models/kirinuki.tflite",
  tasksVisionWasmUrl: "/wasm/tasks-vision",  // @mediapipe/tasks-vision の wasm
  background: [0, 0, 1],                     // 置き換える背景の色（RGB、0〜1）。既定は緑
});
```

## ライセンス

このパッケージのコードは MIT License（[LICENSE](./LICENSE)）。
モデル `kirinuki.tflite` は CC BY-SA 4.0。依存の MediaPipe Tasks Vision と、モデルの初期値の selfie_segmenter は Apache License 2.0。出典は [NOTICE](./NOTICE) にある。
