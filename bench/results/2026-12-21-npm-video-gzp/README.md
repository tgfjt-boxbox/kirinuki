# 動画用の重みを Apache-2.0 だけで作った `gzp_384_s0` に替える（2026-12-21、#338）

`npm/kirinuki-video.tflite` と `npm/kirinuki-video.json` は、EasyPortrait・HaGRID・IPN Hand で学んだ `selfp8bw4_384_s2`（CC BY-SA 4.0、SHA-256 の先頭 `27248105`）だった。#337 で既定の重みを Apache-2.0 だけで作った `gzr75_384_s2` に替えたので、動画用の重みも同じデータと同じ設定に `--prev-mask` だけを足して作り直した。これでパッケージの重みはどちらも Apache-2.0 になる。

今の `npm/kirinuki-video.tflite` は SHA-256 が `a9a45eca…`（`a9a45eca3a91151b6f3115285b3fbac0933ca8a0c991d16e17f9cac9a12e5345`）。既定の `npm/kirinuki.tflite` は `5b638764…` のままで変えていない。

## 結果（パッケージで順に流す）

`scripts/build_npm.sh` で組んだパッケージで、手がとても近い動画 2 本の全 1,623 フレームを、動画ごとに頭から順に `segment()` に流した（各 1 回）。正解のある 163 フレームで、人物 IoU をフレームごとに平均した。横切る場面は 30sec-hands の 440〜540（11 フレーム）。

| Apple M5 Max、Chrome 159 headless | 横切る場面（11） | 場面の外（152） |
| --- | --- | --- |
| 既定 `gzr75_384_s2`（GPU） | 0.9674 | 0.9864 |
| 既定 `gzr75_384_s2`（CPU） | 0.9667 | 0.9864 |
| **`video: true` の `gzp_384_s0`（GPU）** | **0.9696** | 0.9853 |
| **`video: true` の `gzp_384_s0`（CPU）** | **0.9700** | 0.9853 |
| PyTorch の `gzp_384_s0`（同じ順に流す、#338） | 0.9693 | 0.9853 |
| 前の `video: true` の `selfp8bw4_384_s2`（GPU、2026-12-20-npm-gzr75） | 0.9757 | 0.9855 |

- 横切る場面は既定より +0.002〜0.003、場面の外は −0.0011。ブラウザの値は PyTorch と 0.0007 以内で一致する。GPU と CPU のマスクの一致（0.5 で二値化した IoU）は 163 フレームの平均 0.9987、最小 0.9958
- 既定の行は 2026-12-20-npm-gzr75 の 0.9674 / 0.9667 と同じ。同じ重みを同じ手順で流したことの確かめ
- 同じマスクを 1440×1080 に引き伸ばして `bench/eval_greenscreen.py` で採点した（`eval_seq.json`）。指（929 本）は既定も `gzp_384_s0` も 100% 残る。1080p の輪郭の誤差は既定 0.1642、`gzp_384_s0` 0.1715（約 4% 大きい）。人物 IoU は 0.9845 と 0.9835、Boundary F は 0.9566 と 0.9591
- `export` のときに、MediaPipe と PyTorch の出力を gsall の 27 フレームで比べた。差は最大 5.3e-3、0.5 で二値化した一致は最小 0.9999。大きさは 249,537 バイトで、前の重みと同じ

### 速さ

GPU を空けて測り直した（2026-12-21 13:01〜13:09、#343 のあと）。同じパッケージで、既定と `video: true`、GPU と CPU の 4 つを交互に 5 回ずつ流した。`segment()` の 1 回ごとの時間から最初の 20 回を除いた 1,603 回の p50 と p95 を回ごとに出し、5 回の中央値と範囲を書いた。回ごとの値は `speed_runs.tsv`（`speed.py` で生の結果から作る）。

| GPU を空けた状態（5 回の中央値 [範囲]） | p50 | p95 |
| --- | --- | --- |
| 既定（GPU） | 4.5 [4.4, 4.5] ms | 5.2 [5.1, 5.3] ms |
| `video: true`（GPU） | 4.7 [4.6, 4.7] ms | 5.5 [5.4, 5.6] ms |
| 既定（CPU） | 7.9 [7.9, 8.1] ms | 9.7 [9.5, 9.9] ms |
| `video: true`（CPU） | 9.4 [8.9, 9.4] ms | 11.1 [10.8, 11.2] ms |

- 20 回すべてで 1,623 フレームを流し、163 枚のマスクを返し、誤りは 0 件。`video: true` の回は 20 回すべてで前のフレームを読む重みを使った（`previous` が真）。5 回目のマスクを `scene.py` で採点すると、上の表の 0.9696 / 0.9853（`video: true`、GPU）と 0.9674 / 0.9864（既定、GPU）に一致した
- 前の動画用の重み（2026-12-20-npm-gzr75）の p95 は GPU 5.4 ms、CPU 10.9 ms。差は 0.1〜0.2 ms で、5 回の範囲の中にある。グラフと大きさが同じなので、速さは変わらないと見てよい
- 既定の GPU の p95 は 2026-12-20 の 5.3 ms と同じ範囲に戻った。PR の中で測った値（下）が揺れたのは、GPU を画像の生成と分け合っていたためと確かめられた

PR #343 の中で、別の処理（画像の生成）が同じ GPU を使っている間に測った値（`raw/seq_*.json`、各 1 回）。npm の README には使っていない。

| GPU を分け合っていた（1 回） | p50 / p95 |
| --- | --- |
| 既定（GPU） | 3.0 / 8.5 ms |
| `video: true`（GPU） | 2.8 / 11.9 ms |
| 既定（CPU） | 8.8 / 9.9 ms |
| `video: true`（CPU） | 10.5 / 11.7 ms |

## 種のばらつき（PyTorch、#338）

同じデータ・設定の 4 つの種。手がとても近い動画 2 本を PyTorch で頭から順に流し（自分の出力を前のマスクにする）、`2026-12-14-npm-video/scene.py` で採点した。

| | 種0（同梱） | 種1 | 種2 | 種3 | 平均 |
| --- | --- | --- | --- | --- | --- |
| `gzr75`（既定の作り方）の横切る場面 | 0.9650 | 0.9649 | 0.9671 | 0.9677 | 0.9662 |
| `gzp_384` の横切る場面 | 0.9693 | 0.9729 | 0.9744 | 0.9733 | **0.9725** |
| `gzr75` の場面の外（152） | 0.9864 | 0.9866 | 0.9864 | 0.9864 | 0.9865 |
| `gzp_384` の場面の外 | 0.9853 | 0.9853 | 0.9861 | 0.9856 | 0.9856 |

静止部のちらつき（‰、低いほど良い。`bench/eval_flicker.py score … --ref gzr75`）:

| | 種0（同梱） | 種1 | 種2 | 種3 | 平均 |
| --- | --- | --- | --- | --- | --- |
| gsl300 `gzr75` | 2.42 | 2.51 | 2.63 | 2.58 | 2.54 |
| gsl300 `gzp_384` | 1.78 | 1.63 | 1.80 | 1.70 | **1.73（−32%）** |
| flick300 still の差 | −0.03 | −0.03 | −0.06 | −0.03 | −0.04 |
| flick300 false の差 | +0.07 | +0.03 | −0.02 | +0.03 | +0.03 |

- 4 つの種すべてで、横切る場面は `gzr75` の 4 つの種すべてを上回り、gsl300 のちらつきは下がる
- 種は、評価に使った場面で選ぶと期待値がずれるので、評価の前に種0 に決めた。種0 は場面で 4 つの中で一番低い。期待値は平均の行
- 前の動画用の重み `selfp8bw4_384_s2` は、gsl300 の still を前の既定の重みに対して約 25% 下げていた（2026-12-14-npm-video）。`gzp_384` は今の既定の重みに対して同じかそれ以上下げる

## 失うもの

- 横切る場面: 前の動画用の重み 0.9757 から 0.9696 になる（ブラウザの GPU）。前の重みは 4 つの種の中で一番良い種2 を選んでいた。前の作り方の 4 つの種の平均は 0.939 で、`gzp_384` の平均 0.9725 より低い
- 場面の外: 0.9855 から 0.9853
- 前の重みが学習に使った EasyPortrait・HaGRID・IPN Hand と同じ種類の画像での振る舞いは、比べていない

得るもの: ライセンスが CC BY-SA 4.0 から Apache-2.0 になり、出典の表示と継承の条件がなくなる。指は前の重みの 98.9%（2026-12-14-npm-video、PyTorch）に対して 100% 残る。

## 再現

学習（2026-12-20-npm-gzr75 の再現の手順で学習の画像と先生を作ったあと）:

```
agent/train-mps --data commons:bench/results/2026-12-20-npm-gzr75/train_ids.txt --teacher teacher_zr75 --val 200 --size 384 \
  --epochs 16 --batch 16 --lr 0.001 --seed 0 --schedule cosine --hard-targets --freeze-first 78 --box-weight 4 --flip \
  --init selfie_segmenter --prev-mask --name gzp_384_s0
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/gzp_384_s0 gzp_384_s0_256.tflite FRAME...   # .prev.json も書く。画像を渡すと MediaPipe と比べる
.venv/bin/python -I train/tflite_resize.py gzp_384_s0_256.tflite npm/kirinuki-video.tflite 384
cp gzp_384_s0_256.prev.json npm/kirinuki-video.json
```

- `--prev-mask` の前のマスクは、今のフレームの先生のマスクをずらし・太らせ・ぼかしたもの（15% は空）。前の重みと違い、動画のフレームの組（IPN Hand）と `--self-prev` は使わない
- 学習は 16 エポック、約 25 分。この PR のために流し直してはいない

ブラウザ（2026-12-14-npm-video の「再現」と同じ。各回の前に `scripts/build_npm.sh bench/browser/.npm-build`）:

```
python3 bench/browser/serve_latency.py raw/seq_video_gpu.json --port PORT --mask-dir DIR &
agent/chrome-headless --dump-dom 'http://127.0.0.1:PORT/bench/browser/npm_seq.html#gsall/gpu/video'   # video・default、gpu・cpu
.venv/bin/python bench/results/2026-12-14-npm-video/scene.py video_gpu=DIR
```

輪郭と指は、DIR のマスクを双線形で 1440×1080 に引き伸ばしてから `bench/eval_greenscreen.py data/gt1080 eval_seq.json --models oracle_256 --masks default=DIR --masks video=DIR` で採点した。

速さ: 上のブラウザの手順を、出力の名前を `RAW/rN_CONFIG.json`（CONFIG は `default_gpu`・`video_gpu`・`default_cpu`・`video_cpu`）にして、N = 1〜5 の各回で 4 つを順に流す。ほかの処理が GPU を使っていないときに流す。そのあと `python3 -I bench/results/2026-12-21-npm-video-gzp/speed.py RAW > speed_runs.tsv`。
