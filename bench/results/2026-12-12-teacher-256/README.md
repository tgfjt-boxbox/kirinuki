# 先生の箱の外を元の 256 の入力に戻すと、公開の動画のちらつきが減る（#262）

`2026-12-12-still-flicker` で、今の重み（`hyb3bw4_384_s3`）は公開の手話の動画4本で selfie_segmenter よりちらつくと分かった。悪化は gsl-states（上半身、手を腰の前に下ろす）に集まり、シャツの下半分と前腕の内側に穴が開いたり閉じたりする。

原因をたどった（#262 のコメント）:

- 悪化は、前のレシピ `hq384`（先生は全体が `e8z4k`）から `hyb3`（HandLandmarker の手の箱の外を元の selfie_segmenter にした先生）に替えた段で入った。2つの学習の違いは HaGRID の先生だけ
- 元の selfie_segmenter を学習なしで 384 の入力に広げると、gsl-states で 3.45 → 7.16‰ とちらつく。`hyb3` の先生は、箱の外にこの 384 の入力のモデルを使っていた

そこで `train/hyb_teacher.py` の箱の外を、元の 256 の入力の selfie_segmenter（出力を画像の大きさに広げる）にした。箱の中と、手が見つからない画像は前と同じ `e8z4k`。この先生を `teacher_hyb4` と呼ぶ。学習の手順は `2026-12-11-box-weight` と同じで、`--teacher teacher_hyb4` だけが違う。

## 結果

同じ種どうしで比べる。マスクはブラウザの GPU delegate（`bench/browser/greenscreen_masks.html`）。Apple M5 Max、Chrome 159 headless。

静止部分のちらつき（‰、小さいほど良い。`2026-12-12-still-flicker` の4本）:

| | 4本の平均 | alphabets | bicycle | holidays | states |
| --- | --- | --- | --- | --- | --- |
| selfie_segmenter（元） | 1.87 | 0.23 | 2.22 | 1.59 | 3.45 |
| `hq384_s0`（前の前のレシピ） | 3.15 | 0.40 | 8.20 | 0.78 | 3.24 |
| `hyb3bw4_384_s0` | 2.52 | 0.45 | 3.34 | 0.70 | 5.60 |
| **`hyb4bw4_384_s0`** | **1.66** | 0.43 | 2.28 | 0.86 | **3.07** |
| `hyb3bw4_384_s1` | 2.70 | 0.39 | 3.81 | 0.67 | 5.92 |
| **`hyb4bw4_384_s1`** | **2.01** | 0.43 | 3.75 | 0.71 | **3.17** |
| `hyb3bw4_384_s3`（今の `npm/kirinuki.tflite`） | 3.37 | 0.46 | 6.10 | 0.71 | 6.21 |

- 同じ種の `hyb3` との差（30 組の塊の標準誤差）: 種0 −0.86‰（0.23、`gsl300.json`）、種1 −0.68‰（0.27、種1どうしを比べた `gsl300_s1.json`）
- gsl-states は2つの種とも 3.1 前後に戻り、`hq384` と元の selfie_segmenter の水準になった
- bicycle は前から種で 2.6〜6.1 と揺れる（`hyb3` の4つの種）。2つの種の差はこの揺れの中にある

ほかの物差し（下限を落とさないかを見る）:

| | gs6 人物 IoU（PyTorch） | 指の残り（peace_300） | EP4000 平均 IoU |
| --- | --- | --- | --- |
| `hyb3bw4_384` 4つの種 | 0.9827〜0.9836 | 0.9515〜0.9543 | 0.9756〜0.9758 |
| `hyb4bw4_384_s0` | 0.9794 | 0.9557 | 0.9758 |
| `hyb4bw4_384_s1` | 0.9819 | 0.9487 | 0.9760 |

- 指と EP は `hyb3` の種の幅の中か上（指の標準誤差は1つの種で 0.0086）
- **gs6 は少し下がる**。2つの種の平均 0.9807 で、`hyb3` の4つの種の平均 0.9829 より −0.0022。下がり方は手の形を次々に変える場面に集まる（種0で 0.9775、`hyb3` の種は 0.988〜0.991）。gs6 はグリーンバックの非公開の6本で、同じ部屋で撮った映像なので、公開の動画のちらつきとは測っている物が違う。今の重みを差し替えるかは、この引き換えを見て #262 で決める

## 試して採らなかったもの

箱の外を 256 と 384 の確率の平均にした先生（`hyb5`、`hyb3` と `hyb4` の画素の平均）を、種0で学んだ。gs6 の下がりを取り戻しつつ、ちらつきを抑えられるかを見た。

| | 4本の平均 | bicycle | states | gs6 | 指 |
| --- | --- | --- | --- | --- | --- |
| `hyb5bw4_384_s0` | 2.49 | 5.28 | 3.54 | 0.9815 | 0.9536 |

`hyb3bw4_384_s0` との差は −0.03‰（標準誤差 0.28）で、ちらつきの改善がほぼ消える。gs6 は `hyb4` の2つの種の間（0.9794〜0.9819）で、取り戻したとは言えない。採らない。

## 再現

```
.venv/bin/python train/hand_box_mask.py 9000 0 9000
.venv/bin/python train/hyb_teacher.py 9000 0 3000   # 3つ並べて START を 0, 3000, 6000 にすると約6分
agent/train-mps --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt \
  hpaste2:../.cache/train-data/hpaste2_ids.txt --teacher teacher_hyb4 --box-weight 4 --size 384 --epochs 8 --batch 16 --lr 0.001 \
  --seed 0 --schedule cosine --hard-targets --flip --init selfie_segmenter --name hyb4bw4_384_s0
```

`hpaste2` の見本と e8z4k の先生は `2026-12-11-box-weight` の再現の手順と同じ。書き出しは `train/tflite_export.py` と `train/tflite_resize.py`（384）。ちらつきは `2026-12-12-still-flicker/run.sh` の手順で、`--masks` に新しいマスクを足す。数字は `gsl300.json`（`eval_flicker.py score` の出力）。
