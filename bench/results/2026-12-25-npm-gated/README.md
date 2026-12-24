# 同梱の重みを、手のまわりだけ指に強い網を使う 1 つの tflite に差し替える（2026-12-25、#367）

`npm/kirinuki.tflite` を `gzcamb_384_s0` から、3 つの網を 1 つのグラフにまとめたファイルに替える。写真のような場面の正確さ（EasyPortrait）と指の残りを、1 つの網では両立できなかった（#339、#363）。画面のうち手のまわりだけで指に強い網を使うと、両立する。

代わりに、容量は 250 KB から 758 KB に、CPU の経路の時間は約 2.4 倍になる。

`npm/kirinuki.tflite` は SHA-256 が `85223bef…`（`85223bef868d3fd4edf34a48a364dd7954a0ef01e350922053b5de2dba078a2b`、758,317 バイト）。前は `19ffe238…`（2026-12-23-npm-gzcamb）。動画用の `npm/kirinuki-video.tflite` は `f0d63a35…` のままで変えていない。

## 仕組み

`出力 = 土台 + near ×（生徒 − 土台）`

- **土台**（`b5o50`）: 元の selfie_segmenter と、CC0 の写真と生成画像で学んだ 5 つの重みの平均。背景を人と間違えにくいが、指は落とす
- **生徒**（`gzcamb_384_s0`）: 前の同梱の重み。指を残すが、背景を人と間違えやすい
- **near**: 手の箱を学んだ 3 つ目の網（`gate2_384_s0`）の出力を 48×48 の升に平均し、各升で 6 升以内（画面の 1/8）の最大値をとったもの。手とその近くで 1、ほかで 0 に近い

3 つとも selfie_segmenter と同じ形で、入力は 384。`train/tflite_gate.py` が 1 つのグラフにまとめる。入力と出力の形は selfie_segmenter と同じなので、MediaPipe の ImageSegmenter でファイルを替えるだけで動く。

## 結果

`score.py` で、配る tflite そのものを同じ条件で採点した（`raw/score_*.json`）。

| | 元の selfie_segmenter | 前の同梱 | **今の同梱** |
| --- | --- | --- | --- |
| 人物 IoU（EasyPortrait test 4,000 枚） | 0.9707 | 0.9602 | **0.9715** |
| 同: 人の画素の取りこぼし（人の面積比） | 0.63% | **0.57%** | 0.93% |
| 同: 背景を人とした画素（人の面積比） | 2.62% | 4.08% | **2.21%** |
| 同: 人が 5% を超えて欠ける画像（4,000 枚中） | **48** | 53 | 120 |
| 指の残る割合（HaGRID v1 peace_300、1,422 本。multiclass は 0.909） | 0.660 | 0.918 | **0.927** |
| 指の残る割合（HaGRID v1 palm_300、1,554 本） | 0.603 | 0.858 | **0.893** |
| gs6 の手の場面で IoU 0.95 を下回るフレーム（357 中） | 13（3.64%） | **0** | 2（0.56%） |
| gs6 全体で IoU 0.95 を下回るフレーム（531 中） | 25（4.71%） | **6（1.13%）** | 8（1.51%） |
| 動かない部分のちらつき（gsl300、‰） | 1.70 | 2.14 | **1.64** |
| 手がとても近い動画（ブラウザ GPU、163 フレーム）: 人物 IoU | 0.9633 | **0.9854** | 0.9836 |
| 同: 手の IoU | 0.9274 | **0.9790** | 0.9768 |
| 同: 1080p の輪郭の誤差（小さいほど良い） | 0.2099 | **0.1524** | 0.1662 |
| 同: 指の残る割合（929 本） | 0.948 | **1.000** | 0.999 |
| 同: 両手が体の前を横切る場面（11 フレーム） | 0.7800 | **0.9669** | 0.9667 |
| 容量 | 249,537 | 249,537 | 758,317 |

- EasyPortrait は元の selfie_segmenter を 0.0008 上回る。画像ごとの差の標準誤差は 0.0004 で、約 2 倍。「並んだか、わずかに上」と読む。前の同梱に対する +0.011 は、はっきりした差
- **人が欠ける割合は増えた。** IoU が上がったのは、背景の間違いが減ったため。人が 5% を超えて欠ける画像は、元の 48 枚から 120 枚（3.0%）になる。選択用の 800 枚で欠けが一番増えた 12 枚を見ると、欠けるのは肩と服（柄物、暗い服、画面の下の端）だった。土台の定数 −1 の効果で、欠けと余りは入れ替わる: 選択用の 800 枚で、土台だけの取りこぼしと IoU は、−1 で 1.00%・0.9708、−0.5 で 0.67%・0.9695、0 で 0.41%・0.9657。IoU の条件（0.9707）を満たすのは −1 だけなので −1 にした
- gs6 の前の同梱の全体は、2026-12-23 の表では 0.94%（5 フレーム）だった。`score.py` は tflite（重みが float16）を動かすので、境目の 1 フレームが動いた
- gs6 はグリーンバックの 6 本（公開しない）

### 選び方と、報告用の画像を見た回数

- 土台・生徒・門の定数と広げ方は、選択用の画像（EasyPortrait の 800 枚、`select_peace_300`）と gs6 で選んだ。選択用の 800 枚は表の 4,000 枚に含まれる。除いた 3,200 枚では 0.9717（元は 0.9708、差の標準誤差 0.0004）で、結論は同じ
- gs6 は選ぶときにも見ているので、選択と独立ではない
- 報告用の画像では 3 つの版を測った。1 版目は合格、2 版目は指 0.9015 で不合格、3 版目がこの重み。合格の線（EasyPortrait 0.9707、指 0.909、手 3.0%、全体 4.0%）は、測る前に #367 に書いた
- 生徒と門の種を替えても合格する: 種 1 と 1 で EasyPortrait 0.9713・指 0.930、種 2 と 0 で 0.9715・0.923（PyTorch で合成して測った。経過は #367 のコメント）
- 容量を小さくする案（生徒と門を 1 つの網にする。約 500 KB）は、手の場面 3.4%・全体 3.6%（選択用、2 つの種の平均）で不合格だった（#367 のコメント）

## 速さ

Apple M5 Max、Chrome 159 headless。

MediaPipe の ImageSegmenter（GPU、640×480、`latency.json`、5 回の中央値）:

| | 元の selfie_segmenter | 前の同梱 | 今の同梱 |
| --- | --- | --- | --- |
| 合成まで p50 / p95 | 2.4 / 2.5 ms | 4.7 / 4.9 ms | 7.4 / 7.7 ms |
| マスクを CPU に読み戻すまで p50 / p95 | 3.8 / 4.4 ms | 9.6 / 13.6 ms | 19.5 / 23.4 ms |

- 合成までの p95 は、今の同梱の 5 回とも 9.4 ms 以下（目安は 15 ms）
- VIDEO モードの `segmentForVideo`（読み戻しを含む、1 回、`mp_dropin.json`）: 元 9.3 / 10.3 ms、今の同梱 22.2 / 26.8 ms。640×480 のマスクを引き伸ばして採点すると、人物 IoU 0.9836・指 0.9989（元は 0.9633・0.9483、`eval_dropin.json`）

パッケージ（`npm_selftest.html`、`draw` の最後の 200 回、`raw/selftest_*.json`）:

| | p50 / p95 | 2 つの経路のマスクの一致（IoU） |
| --- | --- | --- |
| GPU の経路 | 1.7 / 1.8 ms（前の同梱は 0.8 / 1.1） | |
| CPU の経路（WebGL と GPU を切った Chrome） | 21.0 / 21.2 ms（前の同梱は 8.8 / 9.1） | 0.9988（最小 0.9966） |

一致は、下の「順に流す」の 163 フレームで、2 つの経路のマスクを 0.5 で二値化して比べた平均。`raw/selftest_auto.json` の `mask_iou_vs_reference` は、GPU の経路と MediaPipe の ImageSegmenter（GPU）の一致で、別の数字。2026-12-23-npm-gzcamb までの README は、これを 2 つの経路の一致と取り違えて書いていた。

## パッケージで順に流す（`video: true` との比べ直し）

手がとても近い動画 2 本の全 1,623 フレームを、頭から順に `segment()` に流した。人物 IoU は正解のある 163 フレーム（1 回）、時間は最初の 20 回を除いた 3 回の中央値 [範囲]（`speed_runs.tsv`）。

| | 横切る場面（11） | 場面の外（152） | p50 | p95 |
| --- | --- | --- | --- | --- |
| 既定（GPU） | 0.9687 | 0.9852 | 7.3 [6.9, 7.5] ms | 8.4 [8.0, 8.4] ms |
| `video: true`（GPU） | **0.9721** | **0.9877** | 4.7 [3.4, 4.9] ms | 5.0 [4.6, 5.6] ms |
| 既定（CPU） | 0.9681 | 0.9854 | 20.3 [20.3, 20.3] ms | 22.3 [21.9, 22.8] ms |
| `video: true`（CPU） | **0.9724** | **0.9878** | 9.0 [9.0, 9.0] ms | 11.0 [10.6, 11.5] ms |

- 輪郭の誤差（1080p）は既定 0.1701、`video: true` 0.1536。指は既定 0.9989（929 本中 1 本を落とす）、`video: true` 1.0000（`eval_seq.json`）
- 動かない部分のちらつきは既定 1.64‰、`video: true` 1.35‰（種 0、2026-12-23-npm-video-gzcbv）で、約 18% 少ない
- 写真のような場面では、既定が大きく上回る。`video: true` の結果と同じ EasyPortrait 800 枚で、既定 0.9725、`video: true` 0.9611（1 枚ずつ）

## 再現

学習の画像: 2026-12-23-npm-gzcamb の 9,600 枚（`train_ids.txt`）、手のない自撮り 1,216 枚（`agent/train-mps --gen selfie 0 1216`、`v00000`〜`v01215`）、CC0 の写真 8,465 枚（`scripts/fetch_pd12m.py get data/pd12m/train_8465.tsv`）。正解は `train/teacher.py`、`train/crop_person.py`、`train/adjudicate.py` で作る。

学習の一覧（どれも `train_ids.txt` の後ろに足す）:

- `big`: 写真の全部（`data/pd12m/train_8465.tsv` の順に `nq<id>`）
- `d5`: 写真の先頭 3,255 枚
- `dpc`: 写真 2,000 枚（`photos_2000.txt`）
- `gate`: `v00000`〜`v01215`

どの学習にも `--val 200 --size 384 --epochs 16 --batch 16 --lr 0.001 --schedule cosine --hard-targets --flip --camera-aug --init selfie_segmenter` を付ける。

| 名前 | 一覧 | `--teacher` | `--seed` | ほか |
| --- | --- | --- | --- | --- |
| `cbs_384_s0`、`cbs_384_s1` | `big` | `teacher_zs75` | 0、1 | `--freeze-first 0 --box-weight 4` |
| `cbc_384_s0` | `big` | `teacher_zc75` | 0 | 同 |
| `cz5_384_s0` | `d5` | `teacher_zc75` | 0 | 同 |
| `czs_384_s0` | `dpc` | `teacher_zs75` | 0 | 同 |
| `gzcamb_384_s0` | `train_ids.txt` だけ | `teacher_zr75` | 0 | `--freeze-first 78 --box-weight 4` |
| `gate2_384_s0` | `gate` | `teacher_zr75_box` | 0 | `--freeze-first 0` |

```
.venv/bin/python -I train/soup.py b5o50 cbs_384_s0=0.1 cbs_384_s1=0.1 cz5_384_s0=0.1 czs_384_s0=0.1 cbc_384_s0=0.1 init=0.5
T=../.cache/train-out
.venv/bin/python -I train/tflite_export.py $T/b5o50 b.tflite --logit-bias=-1
.venv/bin/python -I train/tflite_export.py $T/gzcamb_384_s0 s.tflite --logit-bias=1
.venv/bin/python -I train/tflite_export.py $T/gate2_384_s0 g.tflite --logit-bias=-1
for n in b s g; do .venv/bin/python -I train/tflite_resize.py $n.tflite ${n}384.tflite 384; done
.venv/bin/python -I train/tflite_gate.py b384.tflite s384.tflite g384.tflite npm/kirinuki.tflite
PYTHONPATH=train:bench .venv/bin/python bench/results/2026-12-25-npm-gated/score.py npm/kirinuki.tflite
```

- 書き出しから下は流し直し、上の SHA-256 と同じファイルができた。学習は流し直していない
- PyTorch で動かした `npm/kirinuki.tflite` と MediaPipe の出力の差は、peace_300 と EasyPortrait の 40 枚で最大 1.1e-4、0.5 で二値化した一致は最小 0.99999
- ブラウザの測り方は 2026-12-23-npm-gzcamb と同じ
