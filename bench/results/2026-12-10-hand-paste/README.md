# 大きく開いた手を貼った見本で学び、手がカメラにとても近い場面を直す

公開版の重み（`sg384_nogs_s0`）は、手をカメラのすぐ前で開く場面で、手のひらを丸ごと背景にしていた。学習に使える公開データ（HaGRID、EasyPortrait）に、画面を覆うほど大きな手がほとんどないため（#236 の誤りの分類）。

そこで、HaGRID の開いた手のひら（palm、stop、stop_inverted、four）を切り抜き、画面の 0.6〜1.0 倍に拡大して、EasyPortrait の人物の前に貼った見本を 4,000 枚作り（4割は両手）、今のレシピの学習データに足した（#237）。グリーンバックの映像は使わない。この重み `hq384_s0` を `npm/kirinuki.tflite` にした（#238）。

## 結果

| | selfie_segmenter | selfie_multiclass_256x256 | 前の kirinuki（`sg384_nogs_s0`） | 今の kirinuki（`hq384_s0`） |
| --- | --- | --- | --- | --- |
| 手がとても近い動画: 人物 IoU | 0.9633 | **0.9831** | 0.9395 | 0.9679 |
| 同: 失敗の場面の外 / 中（152 / 11 フレーム） | 0.9812 / 0.7800 | | 0.9696 / 0.6555 | 0.9822 / 0.8307 |
| 同: 1080p の輪郭の誤差（小さいほど良い） | 0.2099 | 0.1898 | 0.2026 | **0.1730** |
| 同: 指の残る割合 | 0.948 | **0.980** | 0.877 | 0.971 |
| 指の残る割合（HaGRID v1 peace_300、1,422 本） | 0.660 | 0.909 | 0.933 | **0.948** |
| 人物 IoU（EasyPortrait test 4,000 枚） | 0.9705 | **0.9803** | 0.9760 | 0.9764 |
| Boundary F（同） | 0.830 | **0.869** | 0.847 | 0.848 |
| 推定の速さ p50 / p95（ms） | | | 9.6 / 13.2 | 9.6 / 13.8 |

- 手がとても近い動画の人物 IoU は +0.0284 で、selfie_segmenter を初めて越えた。輪郭の誤差は4つの中で一番小さい。multiclass にはまだ届かない
- 失敗の場面（30sec-hands の 440〜540 番、両手をカメラのすぐ前で開く）の IoU は 0.6555 → 0.8307。場面の外も良くなった（0.9696 → 0.9822）
- peace_300 と EasyPortrait は保つか良くなった。速さは構成が同じなので変わらない（p95 の差 0.6 ms は、同じ重みを続けて測ったときの幅 12.5〜13.8 ms の中）

### 4つの種

学習の種による揺れを見るため、同じレシピを4つの種で学んだ。貼り込みを足さない基準（`sg384_nogs_s0..s3`）との差は、どの種でもプラス。

| 種 | 手が近い動画 IoU（基準 → 貼り込み） | 場面の外 / 中 | peace_300 | EP 4,000 |
| --- | --- | --- | --- | --- |
| 0 | 0.9395 → 0.9679 | 0.9822 / 0.8307 | 0.948 | 0.9764 |
| 1 | 0.9420 → 0.9690 | 0.9818 / 0.8469 | 0.945 | |
| 2 | 0.9488 → 0.9644 | 0.9796 / 0.8171 | 0.954 | 0.9760 |
| 3 | 0.9520 → 0.9617 | 0.9801 / 0.7831 | 0.946 | |

4つの種の重みの平均（学習なし）は peace_300 0.962 と一番良いが、手が近い動画は 0.9627 で selfie_segmenter を下回るので選ばなかった（#238 のコメント）。

### 種の選び方

上の表は評価用のセットなので、種はこれで選ばない。選択用のセット（HaGRID の select_peace_300 と select_palm_300、評価用と重ならない。#78）の指の残る割合で選んだ（`select_*.json`）。

| 種 | select_peace（1,462 本） | select_palm（1,533 本） |
| --- | --- | --- |
| 0 | 0.9412 | **0.8774** |
| 1 | **0.9419** | 0.8611 |
| 2 | 0.9371 | 0.8656 |
| 3 | 0.9364 | 0.8513 |

peace では4つが標準誤差（0.005〜0.008）の中で並ぶ。palm では種0が一番良く、種1と種3との差は標準誤差の2倍を超える（種0 − 種1 は +0.0163 ± 0.0064）。種0にした。

## 測り方

- **手がとても近い動画**: グリーンバックで撮った評価用の2本（1440×1080、163 フレーム）。マスクはブラウザの GPU delegate（`2026-12-09-browser-gpu-edges` の手順）。映像は公開しない。場面の中と外は `scene.py`
- **peace_300・EasyPortrait**: `train/eval.sh RUN OUT ep`（PyTorch の出力）。前の kirinuki と selfie_segmenter・multiclass の値は `2026-12-09-npm-model` から取った（EasyPortrait は Python の MediaPipe。そこで PyTorch の値と 0.0002 以内で合うことを確かめている）
- **速さ**: `bench/browser/latency.html#MODEL/GPU/moving/5`（640×480 の動く入力、100 フレームを5回）。5回の p50 と p95 の中央値。前と今の重みを同じ時間帯に続けて測った。生の結果は `latency_*.json`。Apple M5 Max、Chrome 159 headless
- **パッケージ**: `scripts/build_npm.sh` → `npm_selftest.html`。独立の ImageSegmenter とマスクの差 0、合成の誤差は最大 0.5 段階

## 再現

```
.venv/bin/python train/hand_paste.py ../.cache/train-data/hpaste2_frames ../.cache/train-data/hpaste2_teacher_e8z4k ../.cache/train-data/hpaste2_ids.txt 4000 0
agent/train-mps --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt hpaste2:../.cache/train-data/hpaste2_ids.txt --teacher teacher_e8z4k --hard-targets --epochs 8 --batch 16 --lr 1e-3 --schedule cosine --flip --init selfie_segmenter --size 384 --seed 0 --name hq384_s0
.venv/bin/python -I train/predict.py ../.cache/train-out/hq384_s0 OUT hagrid data/hagrid_v1/select_palm_300.txt crop43
PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_palm_300 s0=OUT …
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/hq384_s0 OUT_256.tflite
.venv/bin/python -I train/tflite_resize.py OUT_256.tflite npm/kirinuki.tflite 384
```

`hand_paste.py` は種0で同じ見本を作る（先頭 30 枚がバイト単位で一致することを確かめた）。手は HaGRID の train_500 の画像から HandLandmarker で見つけた 2,104 個。
