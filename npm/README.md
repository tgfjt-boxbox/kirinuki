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

## 選ぶ基準

置き換える相手は、MediaPipe の人物セグメンテーションのモデル2つ。速さと「手がカメラにとても近い動画」は実際に使う道（`@mediapipe/tasks-vision` の `ImageSegmenter`、GPU）で、指と EasyPortrait は Python の評価の道で測った（行ごとの測り方は下のリンク先）。

| | selfie_segmenter | selfie_multiclass_256x256 | kirinuki |
| --- | --- | --- | --- |
| 容量 | 250 KB | 16.4 MB | 250 KB |
| 1フレームの推定 p50（640×480） | 4.9 ms | 25.4 ms | 9.6 ms |
| 指の残る割合（ピースサイン） | 0.660 | 0.909 | **0.948** |
| 人物 IoU（EasyPortrait 4,000 枚） | 0.971 | **0.980** | 0.976 |
| 手がカメラにとても近い動画の人物 IoU | 0.963 | **0.983** | 0.968 |

- **kirinuki を選ぶとき**: selfie_segmenter と同じ 250 KB のまま、指を残したい。selfie_segmenter はピースサインの指の3本に1本を消す。kirinuki は multiclass より指を残し、multiclass と比べて容量は 1/65、推定は約 2.6 倍速い。selfie_segmenter より1フレームあたり約 5 ms（p50。p95 では約 8 ms）遅いが、p95 でも 13.8 ms で、30 fps の1フレーム（33 ms）の半分に収まる
- **multiclass を選ぶとき**: 人物全体の輪郭を一番正確にしたく、16.4 MB の容量と1フレーム約 25 ms を払える
- **selfie_segmenter のままでよいとき**: 1フレームの約 5 ms の差も惜しく、指が消えても困らない
- **苦手なこと**: 両手をカメラのすぐ前で大きく開くと、手のひらの一部を背景にすることがある（その場面の人物 IoU 0.83、multiclass より低い）。手がとても近い動画の評価は1人・1部屋の映像だけで測っている

測り方と全部の数字は https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-10-hand-paste にある（selfie_segmenter と multiclass の速さは https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-09-npm-model ）。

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
