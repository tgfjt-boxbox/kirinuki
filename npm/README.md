# kirinuki

ブラウザの中で、カメラの映像から人を切り抜いて背景を置き換える。手と指も残す。
映像はブラウザの外へ送らない。モデルは 760 KB で、パッケージに入っている。GPU（WebGPU）で推定し、WebGPU が使えないブラウザでは CPU（WASM）で推定する。

Replaces the background of a camera video in the browser, keeping hands and fingers. The video never leaves the browser. The 760 KB model ships in the package.

```js
import { createKirinuki } from "@tgfjt-boxbox/kirinuki";
const kirinuki = await createKirinuki(canvas);   // 出力先の canvas（まだ getContext していないもの）
await kirinuki.draw(video);                      // 1フレームを切り抜いて canvas に描く
```

`draw` は `<video>`、`<canvas>`、`<img>`、`ImageBitmap` を受け取る。動画では `requestVideoFrameCallback` などで毎フレーム呼ぶ。
最初の `draw` で入力の大きさが決まり、出力の canvas もその大きさになる。途中で大きさが変わるとエラーになるので、作り直す。

ほかのメソッドとプロパティ:

- `segment(source)`: 合成せずに、入力と同じ大きさの人の確率（`{ width, height, person: Float32Array }`）を返す。GPU の経路では、マスクを CPU に読み戻すぶん `draw` より遅い
- `close()`: 実行中の `draw` と `segment` が終わるのを待って、モデルを解放する
- `backend`: 選ばれた経路。`"gpu"` か `"cpu"`

## 動画では `video: true`

```js
const kirinuki = await createKirinuki(canvas, { video: true });
```

`video: true` にすると、前のフレームの自分の出力も読む動画用の重み（`kirinuki-video.tflite`、250 KB）を使う。動かない部分のちらつきが約 2 割減り、処理も軽い。手がとても近い動画では、切り抜きの正確さ（IoU）も既定の重みよりわずかに高い。代わりに、写真のような場面の正確さは既定の重みより低い（EasyPortrait 800 枚を 1 枚ずつ測って 0.961 と 0.973）。背景の家具などを人と間違えるのが気になるなら、既定の重みを使う。

| 手がとても近い動画2本、順に流す | 両手が体の前を横切る場面（11 フレーム） | それ以外（152 フレーム） | `segment()` の p95（GPU / CPU） |
| --- | --- | --- | --- |
| 既定 | 0.969 | 0.985 | 8.4 / 22.3 ms |
| `video: true` | **0.972** | **0.988** | 5.0 / 11.0 ms（場面の切り替えの判定を含む） |

- 1つのインスタンスには、1つの映像のフレームを順に渡す。作った直後は前のフレームがないものとして始まる。別の映像に切り替えるときは作り直す
- 前のフレームから画面が大きく変わったとき（人が入れ替わる、場面が切り替わる）は、前の出力を読まずに最初のフレームと同じように推定する。32×24 に縮めた灰色の画素の差の平均が 0.06 を越えたときで、手がとても近い動画 2 本ではこれが一度も起きない
- 静止画や、互いに関係のない画像には使わない
- 手話の動画の動かない部分のちらつきは、既定の重みより約 2 割少ない（1.64‰ から 1.35‰。Python で測った）
- 手がとても近い 2 本の動画の 929 本の指をすべて残す（既定の重みは 1 本を落とす）。輪郭の誤差は既定の重みより約 1 割小さい
- 同じ作り方で学んだ4つの重みの平均でも、横切る場面は既定の重みの作り方の4つの平均を少し上回る（0.971 と 0.969。Python で測った）。同梱したのは、評価の前に決めておいた種0
- 人が入れ替わる連続での、既定の重みとの比べ直しはまだしていない
- 測り方: https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-25-npm-gated

## GPU が使えないとき

ブラウザに WebGPU がない（`navigator.gpu` がない）と、`createKirinuki` は CPU の経路を選ぶ。
WebGPU があっても GPU の初期化が失敗したとき（アダプタが見つからない、モデルを WebGPU 向けに組めない、など）は、警告を `console.warn` に出して CPU の経路に切り替える。
CPU の経路では、推論を LiteRT.js の WASM、合成を 2D の canvas で行う。出力の canvas は、GPU の経路では WebGPU の、CPU の経路では 2D のコンテキストになる。
`options.backend` に `"gpu"` か `"cpu"` を渡すと、経路を固定できる。

| 640×480、Apple M5 Max、Chrome headless | `draw` の p50 / p95 | GPU の経路とのマスクの一致（IoU） |
| --- | --- | --- |
| GPU の経路（WebGPU） | 1.7 / 1.8 ms | 1 |
| CPU の経路（WebGL と GPU を切った Chrome） | 21.0 / 21.2 ms | 0.9988 |

CPU の経路の速さは、CPU の速さで大きく変わる（推測。遅い機械では測っていない）。測り方: https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-25-npm-gated

## selfie_segmenter を 1 MB 以下のまま置き換えて、指を残す

kirinuki は、MediaPipe の selfie_segmenter を置き換えるために作った。人物の切り抜きの正確さは落とさずに、selfie_segmenter より多くの指を残す。容量は 3 倍の 758 KB。

| | selfie_segmenter | selfie_multiclass_256x256 | kirinuki |
| --- | --- | --- | --- |
| 容量 | 250 KB | 16.4 MB | 758 KB |
| 1フレームの処理時間（640×480、中央値） | 4.9 ms | 25.4 ms | 19.5 ms |
| ピースサインの指が残る割合 | 66% | 91% | 93% |
| 人物の切り抜きの正確さ（EasyPortrait 4,000 枚） | 0.971 | **0.980** | 0.972 |
| 人物の切り抜きの正確さ（手がカメラにとても近い動画） | 0.963 | 0.982 | **0.984** |

切り抜きの正確さは IoU で測った。IoU は、モデルの切り抜きと正解が重なる割合を 0 から 1 で表す。1 は完全な一致。

- 指を残したいなら、kirinuki を使う。selfie_segmenter は、ピースサインの指を3本に1本の割合で消す。
- 同じ MediaPipe で動かすと、kirinuki の処理は selfie_segmenter より1フレームあたり約 15 ms 遅い。95% のフレームは 23.4 ms 以内で、30 fps の1フレーム 33 ms に収まる。遅さの多くはマスクを CPU に読み戻す分で、GPU の上で合成まで済ませると p95 は 7.7 ms（selfie_segmenter は 2.5 ms）。このパッケージは MediaPipe ではなく WebGPU で動かすので、合成まで含めて p95 1.8 ms で終わる（「GPU が使えないとき」の表）。
- 手がカメラにとても近い動画では、kirinuki は 929 本の指のうち 928 本を残し（multiclass は 97.9%）、人物の切り抜きも multiclass より正確。ピースサインの写真の指も、multiclass と同じかわずかに多く残す。
- 写真のような場面（EasyPortrait）の正確さは、selfie_segmenter と同じかわずかに高い。背景を人と間違える画素は減るが、人の一部（肩や服）が欠ける画像は増える。人が 5% を超えて欠ける画像は、4,000 枚のうち selfie_segmenter が 48 枚、kirinuki が 120 枚。
- 写真のような場面（EasyPortrait）で人物の切り抜きを一番正確にしたいなら、multiclass を使う。容量は kirinuki の約 22 倍で、処理時間は約 1.3 倍になる。
- 指が消えても困らず、容量か処理時間を削りたいなら、selfie_segmenter のままでよい。

### MediaPipe の ImageSegmenter のまま差し替える

`kirinuki.tflite` は selfie_segmenter と入力も出力も同じ形なので、`@mediapipe/tasks-vision` の `ImageSegmenter` でそのまま動く。このパッケージを使わずに、モデルのファイルだけを差し替えてもよい。

```js
const segmenter = await ImageSegmenter.createFromOptions(fileset, {
  baseOptions: { modelAssetPath: "kirinuki.tflite", delegate: "GPU" },  // selfie_segmenter.tflite の代わり
  runningMode: "VIDEO", outputConfidenceMasks: true, outputCategoryMask: false,
});
const result = segmenter.segmentForVideo(video, timestamp);
const person = result.confidenceMasks[0].getAsFloat32Array();  // 人の確率
result.close();                                                // マスクを使い終えたら毎フレーム解放する
```

0.10.22-rc の VIDEO モードで、手がとても近い 2 本の動画では、指が残る割合が 94.8% から 99.9% になり、`segmentForVideo` の p95 は 10.3 ms から 26.8 ms になる。`video: true` の重みは前のフレームの出力を読むので、この使い方はできない。測り方: https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-25-npm-gated

### 苦手な場面

両手をカメラのすぐ前で大きく開くと、kirinuki は手のひらの一部を背景にすることがある。この場面の正確さは 0.967 で、multiclass（0.971）より少し低い。手がとても近い動画は、1人が1つの部屋で撮った映像だけで測った。

### 測り方

3つのモデルを同じ条件で比べるため、処理時間と、手がとても近い動画での正確さは、`@mediapipe/tasks-vision` の `ImageSegmenter` を GPU で動かして測った。このパッケージの経路で順に流したときの正確さは、「動画では `video: true`」の表にある。ピースサインの指と EasyPortrait での正確さは、Python で動かして測った。

- kirinuki の数字と測り方: https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-25-npm-gated
- selfie_segmenter と multiclass の処理時間: https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-09-npm-model

## 中身

LiteRT.js（`@litertjs/core`）の WebGPU で、kirinuki のモデル `kirinuki.tflite` を動かす。入力の縮小と背景の合成も WebGPU で行い、マスクを CPU に読み戻さない。
Google の selfie_segmenter を入力 384×384 で微調整した 3 つの網を、1 つのグラフにまとめたもの。1 つ目が人を切り抜き、2 つ目が指を残して切り抜き、3 つ目が手の場所を見つける。手のまわりだけ 2 つ目の出力を使う。
入力を 384 にした理由は https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-09-bigger-input に、学習の手順は https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/2026-12-25-npm-gated にある（学習のデータは NOTICE）。

## wasm とモデルの取得元

モデルはパッケージの中のファイルを `import.meta.url` からの相対で読む。LiteRT.js の wasm は既定で jsDelivr から取得する。自分で配信するときは options で URL を渡す。

```js
const kirinuki = await createKirinuki(canvas, {
  modelUrl: "/models/kirinuki.tflite",
  litertWasmUrl: "/wasm/litertjs/",  // @litertjs/core の wasm
  // video: true のときは modelUrl に kirinuki-video.tflite を、previousUrl に kirinuki-video.json を渡す
  background: [0, 0, 1],             // 置き換える背景の色（RGB、0〜1）。既定は緑
});
```

## ライセンス

このパッケージのコードは MIT License（[LICENSE](./LICENSE)）。
モデル `kirinuki.tflite` と、動画用の `kirinuki-video.tflite`（と `kirinuki-video.json`）は Apache License 2.0。どちらも Apache License 2.0 のモデルで正解を付けた、自分で生成した画像と CC0 の写真だけで学んだ（動画用は生成した画像だけ）。依存の LiteRT.js と、モデルの初期値の selfie_segmenter も Apache License 2.0。出典は [NOTICE](./NOTICE) にある。
