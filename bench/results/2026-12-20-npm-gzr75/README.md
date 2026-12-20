# 同梱の重みを Apache-2.0 だけで作った `gzr75_384_s2` に差し替える（2026-12-20）

`npm/kirinuki.tflite` は、EasyPortrait と HaGRID で学んだ `hyb8bw4_384_s0`（CC BY-SA 4.0）だった。出典の表示が要るので、実務で selfie_segmenter と差し替える候補にならない。#331 で、Apache-2.0 のモデル（selfie_segmenter・selfie_multiclass・HandLandmarker）と、FLUX.2 klein 4B で生成した画像だけで学んだ `gzr75_384` が、ブラウザの判定の表で `hyb8` に並んだ。#336 で先生の作り方をリポジトリに入れたので、差し替える（#335）。

今の `npm/kirinuki.tflite` は SHA-256 が `5b638764…`（`5b63876434cb8ade15b979ce81ea24ee7e7e0b96c9b644327b96c0499ae7047d`）。前の `hyb8bw4_384_s0` は `5eb5ecd5…`。

## 結果

| | `hyb8bw4_384_s0`（前の同梱） | `gzr75_384_s2`（今の同梱） | 同じ作り方の4つの種 |
| --- | --- | --- | --- |
| 手がとても近い動画: 人物 IoU | 0.9786 | **0.9840** | 0.9839〜0.9843 |
| 同: 手の IoU | 0.9645 | **0.9769** | 0.9763〜0.9771 |
| 同: 1080p の輪郭の誤差（小さいほど良い） | 0.1659 | **0.1623** | 0.1607〜0.1635 |
| 同: 指の残る割合（929 本） | 0.9978 | **1.0000** | 4つとも 1.0000 |
| 同: 両手が体の前を横切る場面（11 フレーム） | 0.9077 | **0.9646** | 0.9616〜0.9655 |
| 指の残る割合（HaGRID v1 peace_300） | **0.9543** | 0.8868 | 0.8741〜0.8868 |
| 人物 IoU（EasyPortrait test 4,000 枚） | **0.9759** | 0.9603 | 0.9603〜0.9626 |
| 推定の速さ p50 / p95（ms、5回の中央値） | 9.6 / 13.4 | 9.7 / 13.7 | |
| MediaPipe の ImageSegmenter（VIDEO）: 人物 IoU / 指 / 場面 | 0.9786 / 0.9968 / 0.9079 | 0.9843 / 1.0000 / 0.9662 | |
| 同: `segmentForVideo` の p50 / p95 | 10.1 / 15.0 ms | 10.5 / 15.5 ms | |

- 手がとても近い動画のどの項目でも、前の同梱の重みより良い。両手が体の前を横切る場面（#318 の手の場面）は 0.908 から 0.965 になった。動画用の重み（`video: true`、0.976）との差が小さくなった
- 失うもの: HaGRID の peace_300 の指は 0.954 から 0.887 になり、multiclass（0.909）を下回る。EasyPortrait は 0.976 から 0.960。どちらも、前の重みが学習に使ったデータと同じ種類の画像
- 速さは、モデルの形と大きさ（249,537 バイト、入力 384）が同じなので変わらない見込み。5回の p50 は 9.4〜9.8 ms で、前の 9.4〜9.7 ms と重なる。MediaPipe の VIDEO の p95 は 1 回だけの計測で、前の 15.0 ms より 0.5 ms 遅い。同時に動いていたほかの処理の揺れと見ている（推測）
- 種は s2。gs6（非公開のグリーンバックの 6 本）の手の場面で IoU 0.95 を下回るフレームの割合が s0・s2・s3 は 0.28%、s1 は 0.84% で、#318 の基準（0.5% 以下）を s1 だけが外れる。残る 3 つのうち s2 が gs6 全体（1.13%）、持ち物（4.3%）、peace_300 で一番良い。EasyPortrait は 4 つで一番低いが、差は 0.0023
- npm の README の multiclass の「手がカメラにとても近い動画」は、今回と同じ測り方（ブラウザの GPU、`greenscreen_masks.html`）の 0.9816 に直した（前の README は 0.983）

## パッケージで順に流す（`video: true` との比べ直し）

npm の README の動画の表と、GPU が使えないときの表は、パッケージ（`scripts/build_npm.sh` で組んだもの。中の `kirinuki.tflite` は `5b638764…`、`kirinuki-video.tflite` は `27248105…` で変えていない）で測り直した。手がとても近い動画 2 本の全 1,623 フレームを、動画ごとに頭から順に `segment()` に流した（各 1 回）。

| Apple M5 Max、Chrome 159 headless | 横切る場面（11） | 場面の外（152） | `segment()` の p50 / p95 |
| --- | --- | --- | --- |
| 既定（GPU） | 0.9674 | 0.9864 | 4.5 / 5.3 ms |
| `video: true`（GPU） | **0.9757** | 0.9855 | 4.7 / 5.4 ms |
| 既定（CPU） | 0.9667 | 0.9864 | 7.9 / 9.6 ms |
| `video: true`（CPU） | **0.9749** | 0.9855 | 9.3 / 10.9 ms |

- `video: true` の得は、前の既定の重みに対しては +0.067 だったが、今の既定の重みに対しては +0.008 になった。場面の外は −0.0009。動画用の重みを作り直すか外すかは #338
- `video: true` の値は 2026-12-14-npm-video の 0.9757 / 0.9749 と同じ。同じ重みを同じ手順で流したことの確かめ
- GPU が使えないとき（`npm_selftest.html`、210 回の `draw` のうち最後の 200 回、各 1 回）: GPU の経路 p50 0.8 / p95 1.1 ms、CPU の経路（`--disable-gpu --disable-webgl --disable-webgpu`）8.0 / 8.4 ms。2 つの経路のマスクの一致（0.5 で二値化した IoU）は 0.9964、差は最大 0.38。前の重みでは 0.9965
- 生の結果: `raw/seq_{default,video}_{gpu,cpu}.json`、`raw/selftest_auto.json`、`raw/selftest_nogpu.json`。手順は 2026-12-14-npm-video と 2026-12-14-npm-webgpu の「測り方」と同じ。場面は `2026-12-14-npm-video/scene.py`

## 測り方

- **手がとても近い動画**: グリーンバックで撮った評価用の 2 本（1440×1080、163 フレーム、公開しない）。マスクは `bench/browser/greenscreen_masks.html` の GPU delegate で作り（Apple M5 Max、Chrome 159 headless）、`bench/eval_greenscreen.py data/gt1080 eval.json --models oracle_256 --masks gpu:hyb8=DIR --masks gpu:gzr75s2=DIR` で採点した（`eval.json`）。場面は `2026-12-10-hand-paste/scene.py`
- **MediaPipe の ImageSegmenter**: `2026-12-14-mediapipe-dropin` の「出し直し方」と同じ（`mp_dropin.json`）。640×480 のマスクを双線形で 1440×1080 に引き伸ばしてから採点した（`eval_dropin.json`）
- **peace_300 と EasyPortrait**: `train/eval.sh ../.cache/train-out/gzr75_384_sK OUT ep`
- **速さ**: `bench/browser/latency.html#gzr75_384_s2/GPU/moving/5`（`latency_gzr75_384_s2.json`）

## 再現

```
agent/train-mps --gen webcam 0 6200      # 学習の画像。今の train/gen.py のプロンプトと種は、学習に使った 8,400 枚の記録と全部一致する
agent/train-mps --gen palms 0 800
agent/train-mps --gen bighands 0 1400
.venv/bin/python -I train/teacher.py webcam 0 1   # palms と bighands も。K N で分けて並べられる
agent/train-mps --data commons:bench/results/2026-12-20-npm-gzr75/train_ids.txt --teacher teacher_zr75 --val 200 --size 384 \
  --epochs 16 --batch 16 --lr 0.001 --seed 2 --schedule cosine --hard-targets --freeze-first 78 --box-weight 4 --flip \
  --init selfie_segmenter --name gzr75_384_s2
.venv/bin/python train/tflite_export.py ../.cache/train-out/gzr75_384_s2 gzr75_384_s2_256.tflite
.venv/bin/python train/tflite_resize.py gzr75_384_s2_256.tflite npm/kirinuki.tflite 384
```

- `train_ids.txt` は学習に使った 8,400 枚（webcam 0〜6199、palms 0〜799、bighands 0〜1399）
- `teacher.py` が作る正解は、学習に使った手元の正解と画素単位で一致する（#336）。最後の 2 行は、手元の学習の結果から `npm/kirinuki.tflite` と同じ SHA-256 のファイルを作り直した
- 学習そのもの（16 エポック、約 25 分）と画像の生成は、この PR のためには流し直していない。生成モデルの出力が機械や版で変わるかは確かめていない
