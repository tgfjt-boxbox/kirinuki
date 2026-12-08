# グリーンバックの正解で selfie_segmenter を微調整する（#215）

**結論: 手がカメラに近い場面で、selfie_segmenter の手の IoU が 0.9075 から 0.980 前後に上がり、multiclass（0.9651）を超えた。種3つでそろう。容量と構造は selfie_segmenter のまま。** EasyPortrait 4,000枚の人物の IoU は前の生徒と同じ水準のまま。

## 学習

今の selfie の生徒のレシピ（`--init selfie_segmenter --epochs 8 --batch 16 --lr 1e-3 --schedule cosine --flip --hard-targets --teacher teacher_e8z4k`、HaGRID 9,000枚と EP train 4,000枚）に、グリーンバックの学習用4本の 3,661 フレームを足しただけ。比べる相手は、同じレシピでグリーンバックを足さない前の生徒 `sg_ft_e8_cos1e3_hard_e8z_s0`。

評価用はグリーンバックの `30sec-hands`（手がカメラに近い）と `hands-near-far`。学習には入れていない。どちらも学習用と同じ人・同じ部屋で撮ったので、別の人や部屋への効き目はここでは測れていない。

## 結果

グリーンバックの評価用2本（`eval_greenscreen.py --split eval`）:

| モデル | 30sec-hands の手の IoU | 30sec-hands の指の残る割合 | hands-near-far の手の IoU |
| --- | --- | --- | --- |
| selfie_segmenter（元） | 0.9075 | 0.9044 | 0.9794 |
| multiclass | 0.9651 | 0.9482 | 0.9834 |
| 前の生徒（グリーンバックなし） | 0.8649 | 0.8055 | 0.9697 |
| グリーンバック入り 種0 | 0.9804 | 1.0000 | 0.9862 |
| グリーンバック入り 種1 | 0.9796 | 0.9998 | 0.9856 |
| グリーンバック入り 種2 | 0.9808 | 1.0000 | 0.9866 |

peace_300 の指（`train/eval.sh`、1,422本）:

| モデル | 指の残る割合 |
| --- | --- |
| selfie_segmenter（元） | 0.6596 ± 0.0231 |
| multiclass | 0.9093 ± 0.0112 |
| 前の生徒 | 0.9086 ± 0.0103 |
| グリーンバック入り 種0 | 0.9128 ± 0.0106 |

EasyPortrait 4,000枚（`train/eval.sh … ep`。元の selfie_segmenter は `eval_person_iou.py --models selfie_segmenter`）:

| モデル | 画像ごとの IoU の平均 | データ全体の IoU | Boundary F の平均 |
| --- | --- | --- | --- |
| selfie_segmenter（元） | 0.9705 | 0.9718 | 0.8302 |
| 前の生徒 | 0.9743 | 0.9752 | 0.8399 |
| グリーンバック入り 種0 | 0.9740 | 0.9749 | 0.8404 |

- **前の生徒は、peace_300 の指では multiclass 並みだったのに、実写の手が近い場面では元の selfie_segmenter より悪かった**（0.8649）。静止画の物差しだけでは見えなかった弱さで、グリーンバックの正解がそれを直した
- グリーンバックの外の実写1枚（非公開のウェブカメラの画像）を目で見ると、どちらのモデルもピースの指を落とし、微調整した方は背景のクッションにも薄くはみ出した。EasyPortrait では損が見えない（前の生徒と 0.0003 差）。別の部屋・別の人の手が近い場面は、まだ測れていない
