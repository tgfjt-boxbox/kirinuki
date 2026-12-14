# npm の GPU の道を、MediaPipe から LiteRT.js の WebGPU に移す（2026-12-14、#285）

npm のパッケージの GPU の道は、MediaPipe の `ImageSegmenter`（GPU delegate）と WebGL2 の合成だった。これを LiteRT.js の WebGPU に替えた。縮小・推論・合成をすべて WebGPU で行い、マスクは CPU に戻さない。同梱の `kirinuki.tflite` は前と同じ重み（`hyb8bw4_384_s0`、SHA-256 の先頭 `5eb5ecd5`）。

## 結果

| 640×480、Apple M5 Max、Chrome 159 headless | `draw` の p50（3回） | `draw` の p95（3回） |
| --- | --- | --- |
| 前の GPU の道（MediaPipe ＋ WebGL2） | 5.3、3.1、3.0 | 9.4、3.3、3.3 |
| 新しい GPU の道（LiteRT.js WebGPU） | 0.9、0.8、0.9 | 1.2、1.4、1.2 |
| CPU の道（`#cpu` に固定、前と同じコード） | 12.8（前のコードで 12.5） | 13.3（前のコードで 14.2） |
| CPU の道（GPU を切った Chrome、自動） | 11.6 | 12.4 |

- p95 の中央値は 3.3 ms から 1.2 ms になった（約 2.8 倍速い）
- 前と新しいものは、同じ道具で交互に流した。前の道の1回目は遅く、9.4 ms だった。GPU の動作の速さ（電源の状態）が回ごとに変わったと考える（推測。確かめていない）
- CPU の道は #281（8.3 / 8.6 ms）より遅く出た。前のコードでも同じように遅いので、変更のせいではない。この時間にほかの処理が CPU を使っていたと考える（推測）

正解との一致（手がとても近い動画2本、163 フレーム、1440×1080）:

| | 人物 IoU | 1080p の輪郭の誤差 | Boundary F | 指（929 本） |
| --- | --- | --- | --- | --- |
| 前の GPU の道（MediaPipe、#279 と同じマスク） | 0.9786 | 0.1659 | 0.9502 | 0.9978 |
| 新しい GPU の道（パッケージの `segment` のマスク） | 0.9789 | 0.1660 | 0.9509 | 0.9968 |

- 正解との一致は変わらない。指の差は 929 本のうち1本
- 前の道のマスクとの一致（人物 IoU）は 0.9964 で、差は最大 0.353。入力を縮める方法が違う。新しい道は、学習と同じく縮める範囲の画素を平均する。MediaPipe は1点を双線形で取る（#132、#284）
- CPU の道のマスクとの一致は 0.9965（GPU を切った Chrome）と 0.9962（`#cpu`）。前は 0.9992 だった。CPU の道は今も、2D の canvas で1点を取る縮め方をしている。CPU の道を学習と同じ縮め方にするのは、別の Issue にする

## 測り方

```
scripts/build_npm.sh bench/browser/.npm-build
python3 bench/browser/serve_latency.py OUT.json --port PORT --mask-dir DIR &
agent/chrome-headless --dump-dom 'http://127.0.0.1:PORT/bench/browser/npm_selftest.html'        # 自動
agent/chrome-headless --dump-dom 'http://127.0.0.1:PORT/bench/browser/npm_selftest.html#cpu'    # CPU に固定
agent/chrome-headless --disable-gpu --disable-webgl --disable-webgpu --dump-dom 'http://127.0.0.1:PORT/bench/browser/npm_selftest.html'
```

- `npm_selftest.html` は 210 回 `draw` し、最初の 10 回を捨てる。1回の時間は、`draw` と、出力の 1 画素を 2D の canvas に写す時間の和。写すときに GPU の仕事の終わりを待つ。前の道具は 60 回で、毎回すべての画素を読み戻していた。新しい道具は WebGPU の canvas も読めるように、出力を 2D の canvas に写して読む。前のパッケージも新しい道具で測り直した（`raw/L_old*.json`）
- 前のパッケージの CPU の道は、MediaPipe を import map に残した一時のページで測った（`raw/C_cpu_old.json`）
- 正解との一致: `bench/browser/npm_masks.html#gt1080/gpu` でパッケージの `segment` のマスクを書き出し、`bench/eval_greenscreen.py data/gt1080 eval.json --models oracle_256 --masks gpu:mediapipe=DIR --masks gpu:npm_webgpu=DIR` で採点した（`eval.json`）。MediaPipe のマスクは #279 のもの
- 生の結果: `raw/L_old{1,2,3}.json`（前の GPU の道）、`raw/L_new{1,2,3}.json`（新しい GPU の道）、`raw/C_cpu.json`、`raw/C_cpu_old.json`、`raw/C_nogpu.json`、`raw/gt1080_masks.json`
- 自動の落ち先: `npm_gpu_fallback.html` は WebGPU 向けのモデルの読み込みを失敗させ、CPU の道で緑の背景が描かれることを確かめる（`cpu rgb=0,255,0`）。`npm_two_instances.html` は1つのページで2つのインスタンスを順に作る（`ok gpu` が2つ）
