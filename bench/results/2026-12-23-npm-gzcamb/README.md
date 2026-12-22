# 同梱の重みを、劣化した画像も見せて学んだ `gzcamb_384_s0` に差し替える（2026-12-23）

`npm/kirinuki.tflite` を `gzr75_384_s2` から `gzcamb_384_s0` に替える（#339）。形と大きさ（249,537 バイト、入力 384）は同じ。学習に使ったのは、どちらも Apache-2.0 のモデルと自分で生成した画像だけ。

変えたのは3つ。

1. **`--camera-aug`**（#353、#354）。生徒にだけ、ぼけ・色のずれ・明るさ・低いコントラスト・ノイズを足した画像を見せる。正解はきれいな画像から作ったまま
2. **遠くに小さく写った人の画像を 1,200 枚足した**（`far`、#340）。学習の画像は 8,400 枚から 9,600 枚
3. **出力に −0.3 を足した**（`train/tflite_export.py --logit-bias -0.3`）。背景を人と間違えるのを減らし、指の残りを少し減らす定数。形も速さも変わらない

今の `npm/kirinuki.tflite` は SHA-256 が `19ffe238…`（`19ffe238ab395ab1ae191d259cc419d93682fd68cae7e63ca45b4ae4b2226370`）。前の `gzr75_384_s2` は `5b638764…`。動画用の `npm/kirinuki-video.tflite` は `a9a45eca…` のままで変えていない。

## 結果

| | `gzr75_384_s2`（前の同梱） | `gzcamb_384_s0` −0.3（今の同梱） | 同じ作り方の4つの種 |
| --- | --- | --- | --- |
| 指の残る割合（HaGRID v1 peace_300。multiclass は 0.909） | 0.887 | **0.918** | 0.914〜0.918 |
| 指の残る割合（HaGRID v1 palm_300） | 0.826 | **0.858** | 0.852〜0.863 |
| 人物 IoU（EasyPortrait test 4,000 枚） | 0.9603 | 0.9602 | 0.9602〜0.9616 |
| 人物 IoU（同、800 枚） | 0.9629 | 0.9622 | 0.9622〜0.9637 |
| gs6 の手の場面で IoU 0.95 を下回るフレーム | 0.28% | **0.00%** | 0.00〜0.56% |
| gs6 全体で IoU 0.95 を下回るフレーム | 1.13% | **0.94%** | 0.94〜1.32% |
| 手がとても近い動画: 人物 IoU | 0.9840 | **0.9854** | ブラウザでは種0だけ |
| 同: 手の IoU | 0.9769 | **0.9790** | |
| 同: 1080p の輪郭の誤差（小さいほど良い） | 0.1623 | **0.1524** | |
| 同: 指の残る割合（929 本） | 1.0000 | 1.0000 | |
| 同: 両手が体の前を横切る場面（11 フレーム。multiclass は 0.971） | 0.9646 | **0.9669** | |
| 推定の速さ p50 / p95（ms、5回の中央値） | 9.7 / 13.7 | 9.3 / 13.6 | |
| MediaPipe の ImageSegmenter（VIDEO）: 人物 IoU / 指 | 0.9843 / 1.0000 | 0.9856 / 1.0000 | |
| 同: `segmentForVideo` の p50 / p95（1 回） | 10.5 / 15.5 ms | 10.5 / 15.6 ms | |

- ピースサインの指が multiclass（16 MB）を上回った。4 つの種すべてで上回る
- EasyPortrait は変わらない。元の selfie_segmenter（4,000 枚で 0.971）にはまだ届かない
- gs6 はグリーンバックの 6 本（公開しない）。手の場面は 357 フレーム、全体は 531 フレーム。0.28% は 1 フレームなので、手の場面の 0.28% と 0.00% の差は 1 フレーム分

### 重みと定数の選び方

- 定数は、選択用の画像だけで選んだ。規則は「選択用の EasyPortrait 800 枚（表の 800 枚と重ならない）で、前の同梱（0.9575）以上になる最大の定数」。−0.25 で 0.9571、−0.3 で 0.9575 だったので −0.3。選択用のピースサイン（`select_peace_300`）は前の同梱 0.902 に対して 0.926
- 選択用の EasyPortrait 800 枚は、表の 4,000 枚の中に含まれる（表の 800 枚、peace_300、palm_300、動画とは重ならない）。選択用を除いた 3,200 枚の人物 IoU は、2 つの平均から計算して前の同梱 0.9610、今の同梱 0.9609 で、結論は変わらない
- 種は、動画用の重みと同じ慣例で種0。ただし、決めたのは 4 つの種の結果（定数 0 のとき）を見たあと。4 つの種はどれも #339 の基準（指 0.902 以上）を満たし、手の場面では種3だけが 0.5% を少し超える（0.56%、2 フレーム）

## パッケージで順に流す（`video: true` との比べ直し）

手がとても近い動画 2 本の全 1,623 フレームを、動画ごとに頭から順に `segment()` に流した。正解のある 163 フレームの人物 IoU の平均（1 回）と、最初の 20 回を除いた 1 回ごとの時間（3 回の中央値 [範囲]、`speed_runs.tsv`）。

| Apple M5 Max、Chrome 159 headless | 横切る場面（11） | 場面の外（152） | p50 | p95 |
| --- | --- | --- | --- | --- |
| 既定（GPU） | **0.9704** | **0.9873** | 4.5 [4.3, 4.6] ms | 5.5 [5.3, 5.6] ms |
| `video: true`（GPU） | 0.9696 | 0.9853 | 4.8 [4.7, 4.8] ms | 5.6 [5.4, 5.7] ms |
| 既定（CPU） | 0.9695 | **0.9874** | 8.1 [8.1, 8.1] ms | 10.0 [9.3, 10.1] ms |
| `video: true`（CPU） | 0.9700 | 0.9853 | 9.0 [8.9, 9.0] ms | 11.0 [10.8, 11.1] ms |

- 横切る場面で、`video: true` は既定と並んだ。前の既定に対しては +0.002 だった。学習の種 4 つの平均（PyTorch で順に流す）では、既定 0.9693、`video: true` の作り方 0.9725 で、+0.003 の差が残る
- 動かない部分のちらつき（gsl300、PyTorch、4 つの種の平均）: 前の既定の作り方 2.54‰、今の既定の作り方 2.18‰、`video: true` の作り方 1.73‰。`video: true` は今の既定より約 21% 少ない（`flicker_gsl300.json`）
- 輪郭の誤差は既定 0.1574、`video: true` 0.1715（約 9% 大きい）。指（929 本）はどちらもすべて残る（`eval_seq.json`）
- 動画用の重みも同じ方法で作り直すかは #356

## GPU が使えないとき

`npm_selftest.html`（210 回の `draw` のうち最後の 200 回）。GPU の経路 p50 0.8 / p95 1.1 ms（1 回）、CPU の経路 8.8 / 9.1 ms（3 回とも p50 8.8、p95 は 9.0〜9.1）。2 つの経路のマスクの一致（0.5 で二値化した IoU）は 0.9963、差は最大 0.39。

CPU の経路は 2026-12-20 の 8.0 / 8.4 ms より遅い。同じ日に前の重みを同じ手順で流しても 8.8 / 9.1 ms だったので（`raw/selftest_nogpu_old_weights.json`）、重みの差ではなく機械の状態の差。

## 測り方

2026-12-20-npm-gzr75 の「測り方」と同じ。`gzcamb03` は `npm/kirinuki.tflite` を `models/` に置いた名前。

- ブラウザ: `greenscreen_masks.html#gt1080/gzcamb03/GPU` → `eval.json`、`mediapipe_dropin.html#gsall/GPU/kirinuki` → `mp_dropin.json`・`eval_dropin.json`、`latency.html#gzcamb03/GPU/moving/5` → `latency_gzcamb03.json`、`npm_seq.html#gsall/{gpu,cpu}/{default,video}` → `raw/seq_*.json`・`eval_seq.json`
- 指、EasyPortrait、gs6 は Python（PyTorch、`train/eval.sh` と同じ入力と大きさの変え方）で測った

## 再現

学習の画像と先生は 2026-12-20-npm-gzr75 の再現の手順に、`agent/train-mps --gen far 0 1200` と、その先生（`train/teacher.py far 0 1`）を足す。

```
agent/train-mps --data commons:bench/results/2026-12-23-npm-gzcamb/train_ids.txt --teacher teacher_zr75 --val 200 --size 384 \
  --epochs 16 --batch 16 --lr 0.001 --seed 0 --schedule cosine --hard-targets --freeze-first 78 --box-weight 4 --flip --camera-aug \
  --init selfie_segmenter --name gzcamb_384_s0
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/gzcamb_384_s0 gzcamb03_256.tflite FRAME... --logit-bias -0.3
.venv/bin/python -I train/tflite_resize.py gzcamb03_256.tflite npm/kirinuki.tflite 384
```

- 書き出しのときに、MediaPipe と PyTorch の出力を gsall の 27 フレームで比べた。差は最大 7.6e-3、0.5 で二値化した一致は最小 0.9999
- 学習は 16 エポック。この PR のために流し直してはいない。最後の 2 行は手元の学習の結果から流し、上の SHA-256 のファイルができた
