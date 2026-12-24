# 同梱の重みを、元の selfie_segmenter と平均し、手のまわりだけ指に強い網を使う 1 つの tflite に差し替える（2026-12-25、#367）

`npm/kirinuki.tflite` を `gzcamb_384_s0` から、3 つの網を 1 つのグラフにまとめたファイルに替える。写真のような場面の正確さ（EasyPortrait）と指の残りを、1 つの網では両立できなかった（#339、#363）。

代わりに、容量は 250 KB から 759 KB に、CPU の経路の時間は約 2 倍になる。

`npm/kirinuki.tflite` は SHA-256 が `20dd7f24…`（`20dd7f245d68e64b49168313e3c042fe3f9af423277e419667fd59cde7b00ea1`、759,341 バイト）。前は `19ffe238…`（2026-12-23-npm-gzcamb）。動画用の `npm/kirinuki-video.tflite` は `f0d63a35…` のままで変えていない。

## 仕組み

```
手から遠い所 = sigmoid((元の網のロジット + 生徒のロジット) / 2 − 0.5)
出力 = 手から遠い所 + near × (sigmoid(生徒のロジット + 1.5) − 手から遠い所)
```

- **元の網**: Google の selfie_segmenter そのまま（入力 256）
- **生徒**（`gzcamb_384_s0`、入力 384）: 前の同梱の重み。指を残すが、背景を人と間違えやすい
- **near**: 手の箱を学んだ網（`gate2_384_s0`、入力 384、ロジットに −1 を足す）の出力を 48×48 の升に平均し、各升で 6 升以内（画面の 1/8）の最大値をとったもの。手とその近くで 1 に、ほかで 0 に近い。手を見落とすこともある

元の網と生徒は間違える場所が違うので、平均すると、人の欠けを増やさずに背景の間違いが減る。選択用の EasyPortrait 800 枚で、人の画素の取りこぼしを 0.65% にそろえて比べた IoU は、元の網 0.9705、生徒 0.9594、2 つの平均 0.9727（192 の格子での近似）。

`train/tflite_gate.py` が 1 つのグラフにまとめる。入力と出力の形は selfie_segmenter と同じなので、MediaPipe の ImageSegmenter でファイルを替えるだけで動く。

## 結果

`score.py` で、配る tflite そのものを同じ条件で採点した（`raw/score_*.json`）。

| | 元の selfie_segmenter | 前の同梱 | **今の同梱** |
| --- | --- | --- | --- |
| 人物 IoU（EasyPortrait test 4,000 枚） | 0.9707 | 0.9602 | **0.9716** |
| 同: 人の画素の取りこぼし（人の面積比） | 0.63% | **0.57%** | **0.57%** |
| 同: 背景を人とした画素（人の面積比） | 2.62% | 4.08% | **2.59%** |
| 同: 人が 5% を超えて欠ける画像（4,000 枚中） | 48 | 53 | **36** |
| 指の残る割合（HaGRID v1 peace_300、1,422 本。multiclass は 0.909） | 0.660 | **0.918** | 0.917 |
| 指の残る割合（HaGRID v1 palm_300、1,554 本） | 0.603 | 0.858 | **0.898** |
| gs6 の手の場面で IoU 0.95 を下回るフレーム（357 中） | 13（3.64%） | **0** | 1（0.28%） |
| gs6 全体で IoU 0.95 を下回るフレーム（531 中） | 25（4.71%） | **6（1.13%）** | 10（1.88%） |
| 動かない部分のちらつき（gsl300、‰） | **1.70** | 2.14 | 1.86 |
| 手がとても近い動画（ブラウザ GPU、163 フレーム）: 人物 IoU | 0.9633 | **0.9854** | 0.9824 |
| 同: 手の IoU | 0.9274 | **0.9790** | 0.9734 |
| 同: 1080p の輪郭の誤差（小さいほど良い） | 0.2099 | **0.1524** | 0.1743 |
| 同: 指の残る割合（929 本） | 0.948 | **1.000** | **1.000** |
| 同: 両手が体の前を横切る場面（11 フレーム） | 0.7800 | **0.9669** | 0.9656 |
| 容量（バイト） | 249,537 | 249,537 | 759,341 |

- EasyPortrait は元の selfie_segmenter を 0.0009 上回る。画像ごとの差の標準誤差は 0.0002 で、差はその約 5 倍
- **悪くなるもの**: 手がとても近い動画では、前の同梱より人物 IoU が 0.003 低く、輪郭の誤差が約 14% 大きい（どちらも元よりは大きく良い）。gs6 全体で 4 フレーム、手の場面で 1 フレーム増える
- 元の網の間違いを引き継ぐことがある。元の網が顔や体を落とす画像では、前の同梱で残っていた人が欠けうる（独立検証で見た最悪の 1 枚は、顔の上半分が消えた）。欠ける画像の総数は減る
- gs6 の前の同梱の全体は、2026-12-23 の表では 0.94%（5 フレーム）だった。`score.py` は tflite（重みが float16）を動かすので、境目の 1 フレームが動いた
- gs6 はグリーンバックの 6 本（公開しない）

### 選び方と、報告用の画像を見た回数

- 定数は、選択用の画像（EasyPortrait の 800 枚、`select_peace_300`）で選んだ。平均の定数 −0.5 は、取りこぼしが元以下（0.70% 以下）になる中で IoU が一番高いもの。生徒の定数 1.5 は、指が 0.930 以上になる一番小さいもの。門の定数と広げ方は前の版で決めたまま
- 選択用の 800 枚は表の 4,000 枚に含まれる。除いた 3,200 枚では 0.9716（元は 0.9708、差の標準誤差 0.0002）で、結論は同じ
- 報告用の画像では 5 つの版のうち 4 つを測った。この重みは 4 回目。合格の線（EasyPortrait 0.9707、指 0.909、手 3.0%、全体 4.0%、欠ける画像 60 枚、輪郭の誤差 0.1745）は、測る前に #367 に書いた
- 前の版（土台を元の網と学習した網の重みの平均にして、定数を −1 にしたもの）は EasyPortrait 0.9715・指 0.927 で線を満たしたが、人が 5% を超えて欠ける画像が 120 枚に増えたので、この版に替えた
- 種を替えた組（生徒と門の種 1）でも同じ: EasyPortrait 0.9716・指 0.932・欠ける画像 38 枚（`raw/score_other_seed.json`）

## 速さ

Apple M5 Max、Chrome 159 headless。

MediaPipe の ImageSegmenter（GPU、640×480、`latency.json`、5 回の中央値）:

| | 元の selfie_segmenter | 前の同梱 | 今の同梱 |
| --- | --- | --- | --- |
| 合成まで p50 / p95 | 2.3 / 2.4 ms | 6.0 / 7.0 ms | 6.5 / 6.9 ms |
| マスクを CPU に読み戻すまで p50 / p95 | 4.0 / 8.1 ms | 9.4 / 13.5 ms | 19.7 / 23.1 ms |

- 合成までの p95 は、今の同梱の 5 回とも 8.5 ms 以下（目安は 15 ms）
- VIDEO モードの `segmentForVideo`（読み戻しを含む、1 回、`mp_dropin.json`）: 元 9.3 / 10.3 ms、今の同梱 21.7 / 25.2 ms。640×480 のマスクを引き伸ばして採点すると、人物 IoU 0.9824・指 1.0000（元は 0.9633・0.9483、`eval_dropin.json`）

パッケージ（`npm_selftest.html`、`draw` の最後の 200 回、`raw/selftest_*.json`）:

| | p50 / p95 | 前の同梱 |
| --- | --- | --- |
| GPU の経路 | 1.6 / 1.8 ms | 0.8 / 1.1 ms |
| CPU の経路（WebGL と GPU を切った Chrome） | 18.2 / 18.5 ms | 8.8 / 9.1 ms |

2 つの経路のマスクを 0.5 で二値化した一致（IoU）は、下の「順に流す」の 163 フレームの平均で 0.9989（最小 0.9966）。`raw/selftest_auto.json` の `mask_iou_vs_reference`（0.9972）は、GPU の経路と MediaPipe の ImageSegmenter（GPU）の一致で、別の数字。2026-12-23-npm-gzcamb までの README は、これを 2 つの経路の一致と取り違えて書いていた。

## パッケージで順に流す（`video: true` との比べ直し）

手がとても近い動画 2 本の全 1,623 フレームを、頭から順に `segment()` に流した。人物 IoU は正解のある 163 フレーム（1 回）、時間は最初の 20 回を除いた 3 回の中央値 [範囲]（`speed_runs.tsv`）。場面ごとの IoU は `python3 bench/results/2026-12-14-npm-video/scene.py NAME=MASK_DIR` が、`npm_seq.html` と `greenscreen_masks.html` の書いたマスクから出す（マスクは公開しない）。

| | 横切る場面（11） | 場面の外（152） | p50 | p95 |
| --- | --- | --- | --- | --- |
| 既定（GPU） | 0.9676 | 0.9842 | 7.1 [7.1, 7.2] ms | 8.2 [8.0, 8.3] ms |
| `video: true`（GPU） | **0.9721** | **0.9877** | 4.7 [3.4, 4.9] ms | 5.0 [4.6, 5.6] ms |
| 既定（CPU） | 0.9671 | 0.9843 | 17.4 [17.3, 17.4] ms | 19.8 [19.5, 20.0] ms |
| `video: true`（CPU） | **0.9724** | **0.9878** | 9.0 [9.0, 9.0] ms | 11.0 [10.6, 11.5] ms |

- 輪郭の誤差（1080p）は既定 0.1773、`video: true` 0.1536。指（929 本）はどちらもすべて残る（`eval_seq.json`）
- 動かない部分のちらつきは既定 1.86‰、`video: true` 1.35‰（種 0、2026-12-23-npm-video-gzcbv）で、約 27% 少ない
- 写真のような場面では、既定が上回る。`video: true` の結果と同じ EasyPortrait 800 枚で、既定 0.9723、`video: true` 0.9611（1 枚ずつ）。`video: true` を同じ形にするのは #370

## 再現

学習の画像は、2026-12-23-npm-gzcamb の 9,600 枚（`train_ids.txt`、生徒と門）と、手のない自撮り 1,216 枚（`agent/train-mps --gen selfie 0 1216`、`v00000`〜`v01215`、門だけ）。どれも FLUX.2 klein 4B で生成した。正解は `train/teacher.py`。

- 生徒 `gzcamb_384_s0`: 2026-12-23-npm-gzcamb の再現の手順
- 門 `gate2_384_s0`: `gate_ids.txt` は `train_ids.txt` の後ろに `v00000`〜`v01215` を足したもの

```
agent/train-mps --data commons:gate_ids.txt --teacher teacher_zr75_box --val 200 --size 384 --epochs 16 --batch 16 --lr 0.001 \
  --schedule cosine --hard-targets --freeze-first 0 --flip --camera-aug --init selfie_segmenter --seed 0 --name gate2_384_s0
T=../.cache/train-out
.venv/bin/python -I train/tflite_export.py $T/gzcamb_384_s0 s.tflite --logit-bias=1.5
.venv/bin/python -I train/tflite_export.py $T/gate2_384_s0 g.tflite --logit-bias=-1
for n in s g; do .venv/bin/python -I train/tflite_resize.py $n.tflite ${n}384.tflite 384; done
.venv/bin/python -I train/tflite_gate.py models/selfie_segmenter.tflite s384.tflite g384.tflite npm/kirinuki.tflite --mean-bias=-1.25
PYTHONPATH=train:bench .venv/bin/python bench/results/2026-12-25-npm-gated/score.py npm/kirinuki.tflite
```

- `--mean-bias` は、書き出しで生徒のロジットに足した 1.5 の半分を引いて −0.5 − 0.75 = −1.25
- PyTorch で動かした `npm/kirinuki.tflite` と MediaPipe の出力の差は、peace_300 と EasyPortrait の 40 枚で最大 7.4e-5、0.5 で二値化した一致は 1.00000
- ブラウザの測り方は 2026-12-23-npm-gzcamb と同じ
