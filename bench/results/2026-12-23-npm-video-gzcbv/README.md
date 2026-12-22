# 動画用の重みを、劣化した画像も見せて学んだ `gzcbv2_384_s0` に替える（2026-12-23、#356）

`npm/kirinuki-video.tflite` と `npm/kirinuki-video.json` を `gzp_384_s0` から替える。既定の重み（2026-12-23-npm-gzcamb）と同じ画像・同じ設定に `--prev-mask` を足して学び、同じ定数 −0.3 を出力に足した。形、大きさ（249,537 バイト）、ライセンス（Apache-2.0 だけ）は変わらない。

`npm/kirinuki-video.tflite` は SHA-256 が `f0d63a35…`（`f0d63a351f71cf7a74cc491be4149da4f128b23cf26cfce642c67b41b780e46f`）。前は `a9a45eca…`。既定の `npm/kirinuki.tflite` は `19ffe238…` のままで変えていない。

## 結果（パッケージで順に流す）

手がとても近い動画 2 本の全 1,623 フレームを、動画ごとに頭から順に `segment()` に流した。正解のある 163 フレームの人物 IoU の平均（1 回）と、最初の 20 回を除いた 1 回ごとの時間（3 回の中央値 [範囲]、`speed_runs.tsv`）。

| Apple M5 Max、Chrome 159 headless | 横切る場面（11） | 場面の外（152） | p50 | p95 |
| --- | --- | --- | --- | --- |
| 既定（GPU） | 0.9704 | 0.9873 | 4.5 [4.4, 4.5] ms | 5.4 [5.1, 5.4] ms |
| **`video: true`（GPU）** | **0.9721** | **0.9877** | 4.6 [4.3, 4.7] ms | 5.4 [5.2, 5.7] ms |
| 既定（CPU） | 0.9695 | 0.9874 | 8.1 [8.1, 8.1] ms | 9.8 [9.5, 9.9] ms |
| **`video: true`（CPU）** | **0.9724** | **0.9878** | 9.0 [8.9, 9.0] ms | 10.8 [10.7, 11.0] ms |
| 前の `video: true`（GPU） | 0.9696 | 0.9853 | | |

- 輪郭の誤差（1080p、小さいほど良い）は既定 0.1574、`video: true` 0.1536、前の `video: true` 0.1715。指（929 本）はすべて残る（`eval_seq.json`）

## 4 つの種（PyTorch で順に流す）

替える条件は学習の前に #356 に書いた。4 つの種の平均で見て、すべて満たした。

| | 種0（同梱） | 種1 | 種2 | 種3 | 平均 | 既定の 4 つの平均 | 条件 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 横切る場面 | 0.9718 | 0.9729 | 0.9701 | 0.9704 | **0.9713** | 0.9693 | 既定 −0.001 以上 |
| 場面の外 | 0.9876 | 0.9881 | 0.9878 | 0.9879 | **0.9879** | 0.9872 | 既定 −0.001 以上 |
| 動かない部分のちらつき（gsl300、‰） | 1.35 | 1.54 | 1.42 | 1.46 | **1.44（−34%）** | 2.18 | −20% 以下 |
| gs6 の手の場面で IoU 0.95 を下回るフレーム | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.21% | 0.5% 以下 |
| 指 peace_300（前のマスクなしの 1 枚） | 0.922 | 0.918 | 0.915 | 0.917 | 0.918 | 0.916 | 0.902 以上 |
| 人物 IoU（EasyPortrait 800 枚、同） | 0.9611 | 0.9615 | 0.9611 | 0.9617 | 0.9614 | 0.9629 | なし |

- 種0 は学習の前に決めた
- 定数 −0.3 は、この重みのために選び直していない。既定の重みで選んだ値にそろえた。そろえると決めたのは、定数 0 の結果（指 0.925〜0.934、EasyPortrait 0.9585〜0.9594、種0・1 の横切る場面 0.9747・0.9757）を見たあと。定数 0 の方が横切る場面は良いが、EasyPortrait が前の動画用の重みより 0.005 下がるので採らなかった

## 失うもの

- EasyPortrait 800 枚（1 枚ずつ）は、前の動画用の重み 0.9632 から 0.9611 に下がる。代わりに指（peace_300）は 0.866 から 0.922 に、gs6 全体で IoU 0.95 を下回るフレームは 2.07% から 1.13% になる
- 別の人が入れ替わる連続での比べ直しはしていない

## 再現

```
agent/train-mps --data commons:bench/results/2026-12-23-npm-gzcamb/train_ids.txt --teacher teacher_zr75 --val 200 --size 384 \
  --epochs 16 --batch 16 --lr 0.001 --seed 0 --schedule cosine --hard-targets --freeze-first 78 --box-weight 4 --flip --camera-aug --prev-mask \
  --init selfie_segmenter --name gzcbv2_384_s0
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/gzcbv2_384_s0 video_256.tflite FRAME... --logit-bias -0.3
.venv/bin/python -I train/tflite_resize.py video_256.tflite npm/kirinuki-video.tflite 384
cp video_256.prev.json npm/kirinuki-video.json
```

書き出しのときに、MediaPipe と PyTorch の出力を gsall の 27 フレームで比べた。差は最大 8.2e-3、0.5 で二値化した一致は最小 0.9999。ブラウザの測り方は 2026-12-21-npm-video-gzp と同じ（`npm_seq.html#gsall/{gpu,cpu}/{default,video}`、`scene.py`、`speed.py`）。
