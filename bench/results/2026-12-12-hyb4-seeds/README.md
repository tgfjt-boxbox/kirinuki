# パッケージの重みを teacher_hyb4 の生徒に差し替える（2026-12-12）

`2026-12-12-teacher-256` で、先生の手の箱の外を元の 256 の入力にした `teacher_hyb4` で学ぶと、公開の手話の動画（gsl300）のちらつきが減ると分かった。種は2つだった。種を4つにそろえ、`npm/kirinuki.tflite` を差し替えるかを決めた（#264）。

レシピは `hyb4bw4_384` で、`2026-12-12-teacher-256` の再現の手順と同じ。種だけを 0〜3 に変えた。学習のデータは HaGRID・EasyPortrait・hpaste2 だけで、グリーンバックの映像は入らない。

## 結果

静止部分のちらつき（‰、小さいほど良い。マスクはブラウザの GPU delegate、Apple M5 Max、Chrome 159 headless）。差は同じ種の `hyb3bw4_384` との差で、30 組の塊の標準誤差をかっこに書いた:

| 種 | `hyb3bw4_384` | `hyb4bw4_384` | 差 | gsl-states（hyb3 → hyb4） |
| --- | --- | --- | --- | --- |
| 0 | 2.52 | 1.66 | −0.86（0.23） | 5.60 → 3.07 |
| 1 | 2.70 | 2.01 | −0.68（0.27） | 5.92 → 3.17 |
| 2 | 2.41 | 1.65 | −0.76（0.23） | 5.90 → 3.52 |
| 3 | 3.37 | 1.76 | −1.62（0.34） | 6.21 → 2.93 |
| 平均 | 2.75 | 1.77 | −0.98 | 5.91 → 3.17 |

4つの種すべてで下がった。種3の `hyb3` は今のパッケージの重みで、`hyb4` の4つの種はどれもこれより 1.36〜1.72‰ 少ない（`gsl300.json` の `--ref hyb3bw4_384_s3`）。元の selfie_segmenter は 1.87‰。

ほかの物差し:

| | gs6 人物 IoU（PyTorch） | 指の残り（peace_300） | EP4000 平均 IoU |
| --- | --- | --- | --- |
| `hyb3bw4_384` 4つの種 | 0.9827〜0.9836（平均 0.9829） | 0.9515〜0.9543 | 0.9756〜0.9758 |
| `hyb4bw4_384_s0` | 0.9794 | 0.9557 | 0.9758 |
| `hyb4bw4_384_s1` | 0.9819 | 0.9487 | 0.9760 |
| **`hyb4bw4_384_s2`** | **0.9803** | **0.9522** | **0.9759** |
| `hyb4bw4_384_s3` | 0.9802 | 0.9473 | 未測 |
| `hyb4bw4_384` 平均 | 0.9805 | 0.9510 | |

- gs6 は4つの種の平均で `hyb3` より −0.0024。#264 で決めた許容（−0.003）の中。gs6 はグリーンバックの非公開の6本で、同じ部屋で撮った映像。今の重み（`hyb3` 種3、0.9836）は `hyb3` の中で最も高いので、差し替えで gs6 は 0.9836 → 0.9803（−0.0033）になる
- 指は4つの種の平均が `hyb3` の幅の下の端より 0.0005 低い。1つの種の標準誤差（0.009）よりずっと小さい。種2と今の重み（`hyb3` 種3）を同じ指で対にして比べると −0.0021（標準誤差 0.0045、15 本増えて 18 本減った）で、差は見分けられない

## 決めたこと

`npm/kirinuki.tflite` を `hyb4bw4_384_s2` に差し替える。

- 種2は、ちらつき（1.65‰）が4つの中で最も少なく、gs6（0.9803、`hyb3` の平均から −0.0026）と指（0.9522、`hyb3` の幅の中）が1つの種でも判定を満たす
- 種0はちらつきが同じくらい少なく指も高いが、gs6 が 0.9794（−0.0034）で許容を外れる
- モデルの形と大きさ（249,537 バイト、入力 384）は変わらないので、速さは変わらない

## 再現

```
agent/train-mps --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt \
  hpaste2:../.cache/train-data/hpaste2_ids.txt --teacher teacher_hyb4 --box-weight 4 --size 384 --epochs 8 --batch 16 --lr 0.001 \
  --seed 2 --schedule cosine --hard-targets --flip --init selfie_segmenter --name hyb4bw4_384_s2
.venv/bin/python train/tflite_export.py ../.cache/train-out/hyb4bw4_384_s2 hyb4bw4_384_s2_256.tflite
.venv/bin/python train/tflite_resize.py hyb4bw4_384_s2_256.tflite npm/kirinuki.tflite 384
```

先生 `teacher_hyb4` の作り方は `2026-12-12-teacher-256` の再現の手順。ちらつきは `2026-12-12-still-flicker/run.sh` の手順で、8つのマスクを `--masks` に並べ、`--ref hyb3bw4_384_s3` を付けた（`gsl300.json`）。同じ種どうしの差と標準誤差は種ごとに `--masks` を2つにし、`--ref` を同じ種の `hyb3` にした（`gsl300_s0.json`〜`gsl300_s3.json`）。指は `train/eval.sh` と `bench/finger_paired.py peace_300`。
