# 手の箱の中を重くした学習の重みを同梱する

前の同梱版（`hq384_s0`、`2026-12-10-hand-paste`）は、指の細い所を丸め、両手をカメラのすぐ前で開く場面で手のひらの一部を背景にしていた。#252 で、学習の目標を「箱の外は元の selfie_segmenter、HandLandmarker の手の箱を 2.2 倍に広げた中は e8z4k の先生」に変え、箱の中の画素の損失を4倍にした（PR #253）。4つの種の平均で、体全体と指の両方が前のレシピを上回った。そのうち種3（`hyb3bw4_384_s3`）を `npm/kirinuki.tflite` にした（#254）。グリーンバックの映像は学習に使わない。

## 結果

| | selfie_segmenter | selfie_multiclass_256x256 | 前の kirinuki（`hq384_s0`） | 今の kirinuki（`hyb3bw4_384_s3`） |
| --- | --- | --- | --- | --- |
| 手がとても近い動画: 人物 IoU | 0.9633 | **0.9831** | 0.9679 | 0.9794 |
| 同: 失敗の場面の外 / 中（152 / 11 フレーム） | 0.9812 / 0.7800 | 0.9848 / 0.9712 | 0.9822 / 0.8307 | 0.9867 / 0.9064 |
| 同: 1080p の輪郭の誤差（小さいほど良い） | 0.2099 | 0.1898 | 0.1730 | **0.1569** |
| 同: 指の残る割合（929 本） | 0.948 | 0.980 | 0.971 | **0.997** |
| グリーンバックの6本（gs6）: 人物 IoU | 0.9756 | | 0.9734 | **0.9839** |
| 同: 手の形の映像（hands-shapes、114 フレーム） | 0.9870 | | 0.9644 | **0.9912** |
| 指の残る割合（HaGRID v1 peace_300、1,422 本） | 0.660 | 0.909 | 0.948 | **0.954** |
| 人物 IoU（EasyPortrait test 4,000 枚） | 0.9705 | **0.9803** | 0.9764 | 0.9758 |
| Boundary F（同） | 0.830 | **0.869** | 0.848 | 0.847 |
| 推定の速さ p50 / p95（ms） | | | 9.6 / 13.5 | 9.6 / 13.4 |

- 手がとても近い動画の人物 IoU は +0.0115、失敗の場面は 0.83 → 0.91。multiclass にはまだ届かない
- 輪郭の誤差と指の残る割合は4つの中で一番良い。Boundary F も上がる（0.9325 → 0.9558）ので、マスクが太っただけではない
- gs6 では、前の同梱版は selfie_segmenter を下回っていた（#246）。今の重みは +0.0083 上回り、6本のどれでも selfie_segmenter 以上になった。PyTorch の出力で測った値（#252。前 0.9765、今 0.9836）と、差の向きが合い、大きさも近い（前との差はブラウザ +0.0105、PyTorch +0.0071）
- EasyPortrait は −0.0006。4つの種のどれも −0.0003〜−0.0012 で、#252 で置いた下限（−0.002）の中
- 速さは網が同じなので変わらない（同じ時間帯に続けて5回ずつ測った中央値。p95 の5回の幅は前 13.2〜13.8、今 12.9〜13.5）

### 種の選び方

種は評価用のセットではなく、選択用のセット（HaGRID の select_peace_300 と select_palm_300、評価用と重ならない。#78）の指の残る割合で選んだ（`select_*.json`）。

| | select_peace（1,462 本） | select_palm（1,533 本） |
| --- | --- | --- |
| 前の kirinuki（`hq384_s0`） | 0.9412 | 0.8774 |
| 種0 | 0.9453 | 0.8598 |
| 種1 | 0.9446 | 0.8728 |
| 種2 | 0.9514 | **0.8793** |
| 種3 | **0.9528** | **0.8793** |

palm では種2と種3が同じ、peace では種3が +0.0014（標準誤差 0.0043 の中）。どちらでも下回らない種3にした。前の同梱版との差は peace +0.0116（標準誤差 0.0057）、palm +0.0020（同 0.0073）。

## 測り方

- **手がとても近い動画**: グリーンバックで撮った評価用の2本（1440×1080、163 フレーム）。マスクはブラウザの GPU delegate（`2026-12-09-browser-gpu-edges` の手順）。場面の中と外は `2026-12-10-hand-paste/scene.py`。映像は公開しない
- **gs6**: グリーンバックの6本（上の2本を含む）。マスクは同じくブラウザの GPU delegate。学習に使っていないので、この重みの評価に使える
- **peace_300・EasyPortrait**: `train/eval.sh RUN OUT ep`（PyTorch の出力）。selfie_segmenter と multiclass の値は `2026-12-09-npm-model` から取った
- **速さ**: `bench/browser/latency.html#MODEL/GPU/moving/5`（640×480 の動く入力、100 フレームを5回）。生の結果は `latency_*.json`。Apple M5 Max、Chrome 159 headless
- **パッケージ**: `scripts/build_npm.sh` → `npm_selftest.html`

## 再現

```
.venv/bin/python train/hyb_teacher.py 9000 0 9000
.venv/bin/python train/hand_box_mask.py 9000 0 9000
agent/train-mps --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt hpaste2:../.cache/train-data/hpaste2_ids.txt --teacher teacher_hyb3 --box-weight 4 --size 384 --epochs 8 --batch 16 --lr 0.001 --seed 3 --schedule cosine --hard-targets --flip --init selfie_segmenter --name hyb3bw4_384_s3
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/hyb3bw4_384_s3 OUT_256.tflite
.venv/bin/python -I train/tflite_resize.py OUT_256.tflite npm/kirinuki.tflite 384
```

`hpaste2` の見本は `2026-12-10-hand-paste` の再現の手順で作る。`hyb_teacher.py` と `hand_box_mask.py` は、HaGRID の e8z4k の先生（`.cache/train-data/hagrid_teacher_e8z4k`）があることを前提にする。
