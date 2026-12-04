# 手の推定（HandLandmarker）を Worker に出す（#171）

結論: **手の推定を Worker で3フレームに1回回し、合成のフレームは直近の箱を使って待たないようにすると、合成込み p95 が 13.4 ms から 9.6 ms に下がる。** p50 は 6.0 ms から 6.6〜6.8 ms に少し上がる。

`litert.html` の `LITERT_WEBGPU_HAND_ZOOM_WORKER_COMPOSITE`。`bench/browser/hand_worker.js` が HandLandmarker（GPU、VIDEO モード、手2つまで）を module worker で動かす。ページは、推定が走っていないフレームの3回に1回、フレームを ImageBitmap にして Worker へ渡す。返ってきた手から `handBoxes`（K=6、フレームに収める形）で箱を作り、以後のフレームはその箱で2回目を回す。

MediaPipe の Web 版は Worker の中で `importScripts` を使って wasm の読み込み部分を読む。module worker では `importScripts` が使えないので、同期 XHR と eval に差し替えた。

## 結果（合成込み、ms、4回の中央値）

測り方は `bench/results/2026-12-04-hand-zoom-browser/README.md` と同じ。表は `latency.txt`、生の結果は `latency.json`。

| 入力 | GPUPRE（1回） | DETECT3（同じスレッドで3フレームおき） | WORKER |
| --- | --- | --- | --- |
| static | 3.2 / 3.3 | 6.0 / 13.4 | 6.8 / 9.6 |
| nohand | 3.2 / 3.3 | 3.2 / 10.4 | 3.8 / 6.8 |
| moving | 3.2 / 3.3 | 6.0 / 13.4 | 6.6 / 9.6 |

（p50 / p95）。4回の p95 の幅は 0.3 ms 以内。

手の箱のあるフレームの割合は moving で 0.83（DETECT3 は 0.82）。

## 試して捨てたもの

前の推定が返ったらすぐ次を投げる形（`latency_every_frame.json`）。static で p50 33.4 ms、p95 37.5 ms と大きく悪化した。手の推定が切れ目なく走り、毎フレームの推論と GPU を取り合うのだと推測する（確かめていない）。

## まだ見ていないこと

- 箱は最大で数フレーム遅れる。速く動く手では、箱が手からずれる。マスクの質とちらつきへの影響は、#1 の動画が届いてから測る
- 計測は合成を間を空けずに回す。実際のアプリ（24fps、1フレーム約 41.7 ms）では GPU に空きがあり、結果は変わりうる（推測）
- 1回の読み込みの中で経路と入力を切り替えても、Worker の箱は前の入力のものが数フレーム残る
