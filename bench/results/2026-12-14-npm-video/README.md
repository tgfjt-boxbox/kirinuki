# npm に動画用の重みを足す（2026-12-14、#292、#293）

`createKirinuki(canvas, { video: true })` で、前のフレームの自分の出力も読む重み `kirinuki-video.tflite`（`selfp8bw4_384_s2`、SHA-256 の先頭 `27248105`）を使う。既定の `kirinuki.tflite`（`hyb8bw4_384_s0`、SHA-256 の先頭 `5eb5ecd5`）は変えない。

## 結果

手がとても近い動画2本（gt1080 と同じ 30sec-hands と hands-near-far）の全 1,623 フレームを、動画ごとに頭から順にパッケージの `segment()` に流した。正解のある 163 フレームで、人物 IoU をフレームごとに平均した。「失敗の場面」は、両手が体の前を横切る 30sec-hands の 440〜540（11 フレーム）。

| Apple M5 Max、Chrome 159 headless | 失敗の場面 | 場面の外（152） | `segment()` の p50 / p95 |
| --- | --- | --- | --- |
| 既定（GPU） | 0.9091 | 0.9859 | 4.4 / 5.3 ms |
| **`video: true`（GPU）** | **0.9757** | 0.9855 | 4.2 / 5.1 ms |
| 既定（CPU） | 0.9089 | 0.9859 | 8.1 / 9.8 ms |
| **`video: true`（CPU）** | **0.9749** | 0.9855 | 8.8 / 10.5 ms |
| PyTorch の `selfp8bw4_384_s2`（同じ順に流す） | 0.9755 | 0.9855 | |
| PyTorch の `hyb8bw4_384_s0` | 0.9083 | 0.9858 | |

- 失敗の場面は 0.909 から 0.976 になる。場面の外は −0.0004
- ブラウザの値は PyTorch と 0.0006 以内で一致する。GPU と CPU の道の差は 0.0008
- 速さ: GPU の道では、前のマスクの畳み込みを入力の縮小のシェーダーに足すだけなので、差は回ごとの揺れの中にある（各1回）。CPU の道では JS の畳み込みのぶん、p50・p95 とも約 0.7 ms 増える。`segment()` の時間は、1回あたりのマスクの読み戻しと 640×480 への引き伸ばしを含む。最初の 20 回を除いた 1,603 回
- 既定の道は変わらない。前と同じ1枚ずつの採点（`npm_masks.html#gt1080/gpu`）で、人物 IoU 0.9789、1080p の輪郭の誤差 0.1660、Boundary F 0.9509、指 0.9968。`2026-12-14-npm-webgpu` と同じ値（`raw/default_gt1080_per_image.json`）

### 種のばらつきと、ほかの数字（PyTorch、#292）

同梱したのは3つの種のうち種2。種2 は、測ったどの数字でも3つの種の中で hyb8 との差が一番小さいか一番良かった。この選び方は評価に使った場面を見ているので、期待値は3つの種の平均で見る。

あとで種3 を足して4つの種にした（#301）。種3 は場面の勝ちがほとんどない。

| gt1080 を順に流す | 種0 | 種1 | 種2（同梱） | 種3 | 4つの平均 |
| --- | --- | --- | --- | --- | --- |
| 失敗の場面 | 0.9240 | 0.9498 | 0.9755 | 0.9079 | 0.9393 |
| 場面の外 | 0.9817 | 0.9844 | 0.9855 | 0.9824 | 0.9835 |
| 指（929 本） | 0.9559 | 0.9774 | 0.9892 | 0.9569 | 0.9699 |
| 1080p の輪郭の誤差 | 0.1908 | 0.1798 | 0.1733 | 0.1831 | 0.1818 |

同梱した種2 は、4つの中でこのどの数字でも一番良い。作り直すと、期待値は4つの平均の行になる。

| | 種0 | 種1 | 種2（同梱） | 平均 | hyb8 の種0〜2 の平均 |
| --- | --- | --- | --- | --- | --- |
| 失敗の場面 | 0.9240 | 0.9498 | 0.9755 | 0.9498 | 0.8998 |
| 場面の外 | 0.9817 | 0.9844 | 0.9855 | 0.9839 | 0.9857 |
| 指（peace_300、自分の出力を前のマスクにして2回流す） | 0.9487 | 0.9494 | 0.9466 | 0.9482 | 0.9503（1回） |

| | gs6 順に流す | gs6 1枚ずつ（前のマスクは空） | gsl300 still ‰ | flick300 still ‰ | flick300 false ‰ |
| --- | --- | --- | --- | --- | --- |
| hyb8 種0 | 0.9819 | 0.9819 | 1.55 | 0.77 | 2.60 |
| 種2（同梱） | 0.9846 | 0.9796 | 1.16 | 0.88 | 2.80 |

- 前のマスクが空のとき（1枚目と静止画）は、既定の重みより悪い（gs6 で −0.002）。だから既定は変えず、動画のときだけ選ぶ形にした
- 手話の動画（gsl300）の静止部のちらつきは約 25% 減る。flick300 では still も false も少し増える
- gs6 は非公開の映像なので、数字だけを書く

### 指と 1080p の輪郭（#293 の追記）

gt1080 の 2 本を順に流したマスク（480p のフレーム、PyTorch）を 1440×1080 に引き伸ばし、`bench/eval_greenscreen.py` で採点した。

| | 人物 IoU | Boundary F | 1080p の輪郭の誤差 | 指（929 本） |
| --- | --- | --- | --- | --- |
| 既定（hyb8 種0） | 0.9786 | 0.9512 | 0.1680 | 0.9968 |
| 動画用 種2（同梱） | 0.9843 | 0.9562 | 0.1733 | 0.9892 |
| 動画用 種0 | 0.9760 | 0.9383 | 0.1908 | 0.9559 |

- 同梱の動画用の重みは、gt1080 の指を 929 本のうち約 7 本多く消し、輪郭の誤差は約 3% 大きい
- 種0 は指を約 4% 消す。peace_300（静止画を 2 回流す）では差が出なかったので、動画で前のマスクに引きずられて指が消える見込み（推測）

## 中身

モデルは selfie_segmenter と同じグラフのまま、入力の RGB に、前のフレームの人の確率を 3×3 の畳み込み（1→3 チャンネル、重み 27 個と偏り 3 個）で足したものを読む（#273）。畳み込みの重みは `kirinuki-video.json` にあり、tflite のグラフは変えない。

- GPU の道は、前のフレームの出力を GPU の上の同じバッファから読み、入力の縮小のシェーダーで畳み込みを足す。CPU に読み戻さない
- CPU の道は、前のフレームの出力を JS で持ち、同じ計算をする
- インスタンスを作った直後の前のマスクは空（0）。1つのインスタンスには1つの映像を順に流す

学習（#292）: hyb8 と同じデータに、IPN Hand の train の組（148 本）から取ったフレームの組（t−k, t）2,960 組を足した。IPN の組では、前のフレーム t−k を生徒自身に通した出力（勾配は止める）を前のマスクにする。ほかのデータでは、今のフレームの先生のマスクをずらし・太らせ・ぼかしたものを前のマスクにする（15% は空）。

## 再現

学習:

```
# IPN Hand の動画を ../.cache/z192/ipn/videos/、metadata.csv を ../.cache/z188/ipn/ に置く
.venv/bin/python bench/results/2026-12-14-npm-video/prep_ipn.py 20 0 1          # フレーム t と先生（8つに分けて並べた）
.venv/bin/python bench/results/2026-12-14-npm-video/prep_prevframe.py 0 1        # フレーム t−k
cd ../.cache/train-data && ln -s ipn_teacher_hv ipn_teacher_hyb8 && ln -s ipn_teacher_hv_box ipn_teacher_hyb8_box && ln -s ipn_prev_hv ipn_teacher_hyb8_prev
agent/train-mps --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt \
  hpaste2:../.cache/train-data/hpaste2_ids.txt ipn:bench/results/2026-12-14-npm-video/ipn_ids.txt --teacher teacher_hyb8 \
  --val 200 --size 384 --epochs 8 --batch 16 --lr 0.001 --seed 2 --schedule cosine --hard-targets --box-weight 4 --flip \
  --init selfie_segmenter --prev-mask --prev-empty 0.15 --self-prev --name selfp8bw4_384_s2
.venv/bin/python train/tflite_export.py ../.cache/train-out/selfp8bw4_384_s2 selfp8bw4_384_s2_256.tflite   # .prev.json も書く
.venv/bin/python train/tflite_resize.py selfp8bw4_384_s2_256.tflite npm/kirinuki-video.tflite 384
cp selfp8bw4_384_s2_256.prev.json npm/kirinuki-video.json
```

`ipn_ids.txt` は `prep_ipn.py` が書いた組のうち、学習に使った 2,960 組。`train-mps` は1エポック約 100 秒。

ブラウザ:

```
.venv/bin/python bench/greenscreen_gt.py data/gsall VIDEO...   # 2本の動画の全フレーム、高さ 480
awk -F'\t' 'NR>1 && ($2=="30sec-hands" || $2=="hands-near-far") {print $1}' data/gsall/index.tsv | sort > data/gsall/seq.txt
ls data/gt1080/alpha | sed 's/\.png$//' > data/gsall/ids.txt
scripts/build_npm.sh bench/browser/.npm-build
python3 bench/browser/serve_latency.py OUT.json --port PORT --mask-dir DIR &
agent/chrome-headless --dump-dom 'http://127.0.0.1:PORT/bench/browser/npm_seq.html#gsall/gpu/video'   # video・default、gpu・cpu
python3 bench/results/2026-12-14-npm-video/scene.py video_gpu=DIR
```

`npm_seq.html#SET/BACKEND/MODEL` の MODEL は、`default` と `video` ならパッケージの重み、それ以外なら `models/MODEL.tflite`（`models/MODEL.prev.json` があれば `video: true`）。生の結果は `raw/`（`ms` は `segment()` 1回ごとの時間）。
