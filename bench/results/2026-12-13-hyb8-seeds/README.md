# パッケージの重みを teacher_hyb8（手の箱 1.3 倍）の生徒に差し替える（2026-12-13）

#266 で、先生の手の箱（HandLandmarker の手の箱を中心から何倍に広げた範囲で e8z4k の先生を使うか）を狭めるほど、グリーンバックの手の形の場面で生徒の穴が減ると分かった。箱を 2.2 倍から 1.3 倍にした `teacher_hyb8` で4つの種を学び、`npm/kirinuki.tflite` を差し替えるかを決めた（#268）。

レシピは `hyb4bw4_384`（`2026-12-12-hyb4-seeds`）と同じで、先生と箱の重みの範囲だけを 1.3 倍の箱に変えた。学習のデータは HaGRID・EasyPortrait・hpaste2 だけで、グリーンバックの映像は入らない。

## 結果

| | gs6 人物 IoU（PyTorch） | gs6 手の形の場面 | 指の残り（peace_300） | EP4000 平均 IoU | gsl300 静止部分のちらつき |
| --- | --- | --- | --- | --- | --- |
| `hyb4bw4_384` 4つの種（今のパッケージの作り方） | 0.9794〜0.9819（平均 0.9805） | 平均 0.9814 | 0.9473〜0.9557（平均 0.9510） | 0.9758〜0.9760 | 1.65〜2.01‰（平均 1.77） |
| **`hyb8bw4_384_s0`** | **0.9820** | **0.9838** | **0.9543** | **0.9759** | **1.59‰** |
| `hyb8bw4_384_s1` | 0.9824 | 0.9855 | 0.9494 | 0.9759 | 1.69‰ |
| `hyb8bw4_384_s2` | 0.9821 | 0.9861 | 0.9473 | 0.9760 | 1.60‰ |
| `hyb8bw4_384_s3` | 0.9814 | 0.9851 | 0.9473 | 0.9758 | 1.69‰ |
| `hyb8bw4_384` 平均 | 0.9820 | 0.9851 | 0.9496 | 0.9759 | 1.64‰ |

- gs6 は、hyb8 の4つの種のうち3つが hyb4 の一番良い種（0.9819）より上。平均で +0.0015。gs6 はグリーンバックの非公開の6本で、1人が1つの部屋で撮った映像
- 手の形の場面は平均で +0.0037。#266 の判定（`hyb3` の種の幅 0.988 以上）にはまだ届かない
- ちらつきは同じ種どうしで4つとも hyb4 以下（−0.07、−0.33、−0.05、−0.06‰。標準誤差は 0.06〜0.14）。マスクはブラウザの GPU delegate（Apple M5 Max、Chrome 159 headless）
- 指は平均で −0.0014。1つの種の標準誤差（約 0.009）よりずっと小さい

## 決めたこと

`npm/kirinuki.tflite` を `hyb8bw4_384_s0` に差し替える。

- 種0は、指（0.9543）が4つの中で最も高く、ちらつき（1.59‰）が最も少ない。gs6（0.9820）は4つの平均と同じ
- 今の重み（`hyb4bw4_384_s2`）と比べて、gs6 +0.0017、手の形 +0.0023、指 +0.0021、EP4000 ±0、ちらつき −0.06‰
- モデルの形と大きさ（249,537 バイト、入力 384）は変わらないので、速さは変わらない

## 再現

```
.venv/bin/python train/hand_box_mask.py 9000 0 9000 hyb8 1.3
.venv/bin/python train/hyb_teacher.py 9000 0 3000 hyb8 1.3   # 3つ並べて START を 0, 3000, 6000 にすると約5分
agent/train-mps --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt \
  hpaste2:../.cache/train-data/hpaste2_ids.txt --teacher teacher_hyb8 --box-weight 4 --size 384 --epochs 8 --batch 16 --lr 0.001 \
  --seed 0 --schedule cosine --hard-targets --flip --init selfie_segmenter --name hyb8bw4_384_s0
.venv/bin/python train/tflite_export.py ../.cache/train-out/hyb8bw4_384_s0 hyb8bw4_384_s0_256.tflite
.venv/bin/python train/tflite_resize.py hyb8bw4_384_s0_256.tflite npm/kirinuki.tflite 384
```

`hyb_teacher.py` と `hand_box_mask.py` の4つ目と5つ目の引数（名前と箱の倍率）は、省くと今までどおり `hyb4` と 2.2 倍になる。先生は、START を 0, 3000, 6000 に分けて作った手元の版と、`hyb_teacher.py 9000 0 300 hyb8 1.3` で作り直した 300 枚で比べた。296 枚は1バイトまで一致し、残りの4枚は最後の半端なバッチ（12 枚）の中で、1〜4 画素が ±1 だけ違った（0.5 で切った値は同じ）。箱は 300 枚すべて一致した。

ちらつきは `2026-12-12-still-flicker/run.sh` の手順で、8つのマスクを `--masks` に並べ、`--ref hyb4bw4_384_s2` を付けた（`gsl300.json`）。同じ種どうしの差と標準誤差は種ごとに `--masks` を並べ、`--ref` を同じ種の `hyb4` にした（`gsl300_s0.json`〜`gsl300_s3.json`。`gsl300_s0.json` には箱 1.6 倍の `hyb7bw4_384_s0` も入っている）。指と EP4000 は `train/eval.sh ../.cache/train-out/NAME OUT ep`。gs6 は非公開の映像なので、数字だけを書く。
