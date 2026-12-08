# selfie_segmenter を 384×384 の入力で動かす（#222）

**結論: 同じ重み・同じ容量（249,537 バイト）のまま、入力を 256×256 から 384×384 にして微調整すると、1080p の輪郭の誤差が 17% 下がり、EasyPortrait の人物の IoU も上がった。代わりにブラウザでの推定が約 2.3 ms（31%）遅くなる。** 出力だけを 512×512 にする案は効き目が小さかった。

## 道具

selfie_segmenter は、大きさに依る整数（活性の形、大域平均プーリングの窓と stride、3つの RESIZE_BILINEAR の大きさ）を除けば全部畳み込み。`train/tflite_resize.py IN OUT SIZE` はそれらの整数をその場で書き換え、SIZE×SIZE の入力と出力のモデルを書き出す（224 個の整数、ファイルの長さは同じ）。MediaPipe は入力の大きさをテンソルの形から読むので、そのまま動く。`train/run.py --init selfie_segmenter --size 384` で同じ形のまま微調整できる。

## 再現

```
agent/train-mps --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt greenscreen:GS_TRAIN_IDS --teacher teacher_e8z4k --hard-targets --epochs 8 --batch 16 --lr 1e-3 --schedule cosine --flip --init selfie_segmenter --size 384 --seed 0 --name sg_gs384_s0
.venv/bin/python -I train/tflite_export.py RUN_DIR OUT_256.tflite
.venv/bin/python -I train/tflite_resize.py OUT_256.tflite models/sg_gs384_s0.tflite 384
```

学習は 1 エポック約 61 秒（256 では約 35 秒）。マスクの書き出しと採点は `2026-12-09-browser-gpu-edges/README.md` の手順（ブラウザの GPU delegate）。

## 結果

グリーンバックの評価用2本（1440×1080、163 フレーム、ブラウザの GPU delegate のマスク）と、EasyPortrait の 800 枚（Python の MediaPipe）。

| モデル | 入力 | edge_mae | 手の edge_mae | 手の IoU | 指の残る割合 | EP の IoU の平均 | EP の Boundary F |
| --- | --- | --- | --- | --- | --- | --- | --- |
| selfie_segmenter（元） | 256 | 0.2099 | 0.2285 | 0.9274 | 0.9483 | 0.9718 | 0.8352 |
| `sg_gs_s0` | 256 | 0.1358 | 0.1415 | 0.9852 | 1.0000 | 0.9738 | 0.8396 |
| `sg_gs_s2` | 256 | 0.1347 | 0.1414 | 0.9853 | 1.0000 | 0.9738 | 0.8397 |
| `sg_gs_s2` をそのまま 384 に | 384 | 0.1111 | 0.1086 | 0.9865 | 1.0000 | 0.9656 | 0.8145 |
| `sg_gs320_s0`（320 で微調整） | 320 | 0.1296 | 0.1316 | 0.9854 | 1.0000 | 0.9757 | 0.8463 |
| `sg_gs384_s0`（384 で微調整） | 384 | 0.1114 | 0.1097 | 0.9878 | 1.0000 | 0.9763 | 0.8470 |
| `sg_gs384_s2`（384 で微調整） | 384 | 0.1122 | 0.1087 | 0.9869 | 1.0000 | 0.9761 | 0.8470 |
| 床の目安 `oracle_256` | | 0.0979 | 0.1144 | 0.9962 | 1.0000 | | |

速さ（`bench/browser/latency.html#MODEL/GPU/moving/5`、640×480 の動く入力、マスクの読み戻しまで、5回の p50 の中央値。Apple M5 Max、Chrome 159 headless）:

| 入力 | p50 | p95 |
| --- | --- | --- |
| 256 | 7.5 ms | 10.5 ms |
| 320 | 8.6 ms | 11.5 ms |
| 384 | 9.8 ms | 13.3 ms |

速さは入力の大きさだけで決まり、重みには依らない（同じグラフ）。384 は `sg_gs_s2` をそのまま 384 にしたもので測った。

## 読み方

- **学習なしで入力だけ大きくすると、グリーンバックでは良くなるが EasyPortrait で悪くなる**（0.9738 → 0.9656、IoU が 0.9 未満の画像が 14 → 47 枚）。384 で微調整すると両方で良くなる。種2つでそろう
- EasyPortrait の裾は少し悪い。IoU の下位 1% は `sg_gs_s2` 0.882 に対して 0.861〜0.863。最悪の1枚（元の selfie_segmenter も 0.495 で外す画像）は 0.94 → 0.51〜0.52
- 1080p の誤差は床の目安（30sec-hands 0.109）にまだ届かない。30sec-hands で `sg_gs384_s2` は 0.1267
- **出力だけ 512×512 にする案**（最後の転置畳み込みの stride を 4 にする）は、PyTorch＋PIL の道で −3〜7% にとどまった（#222 のコメント）。床は 0.098 → 0.038 に下がるのに生徒は下がらない。384 の入力は、デコーダーの特徴も 1.5 倍の細かさになる点が違う
- **320 は中間ではなかった。** 速さは +1.1 ms で、EasyPortrait は 384 と同じくらい良く（0.9757、下位 1% は 0.886 で 256 と同じ）、裾も悪くならない。ただし 1080p の誤差は −4% にとどまる
- `eval.md` の `sg_gs_s2_r512` は、学習なしで入力を 512 にしたもの（出力だけ 512 にする案ではない）。グリーンバックでは学習なしの 384 と同じ（0.1110）
- PLAN の目標「速さは selfie_segmenter 以下」には当たらない。24fps の1フレーム 41.7 ms の予算には十分収まる
- peace_300 の指（`train/eval.sh`）は測っていない
