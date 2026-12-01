# selfie_segmenter の生徒: 学習率を cosine で下げると種の揺れが消える（#106）

#104 の EP 4,000枚のレシピ（lr 3e-4 一定、8エポック、最後のエポックを取る）では、選択用のセットの指が種で 0.836〜0.929 と揺れた。この揺れより小さな改善は種1本では判定できない。ここでは `train/run.py --schedule cosine` を足し、学習率を全ステップで 3e-4 から 0 へ cosine で下げた。ほかは #104 と同じ（教師 `teacher_e8zgg4k`、HaGRID 9,000枚＋EP train 4,000枚、batch 16、左右反転、種0〜2）。評価は float16 に丸めた重みで、PyTorch の経路（`train/predict.py` の 256×256 のマスク）。± は標準誤差（指は画像ごとにまとめた対の SE、EP は画像ごとの対の SE）。

## 指（選択用のセット、`fingers_select_*.txt`）

| 種 | select_peace 一定 → cosine | select_palm 一定 → cosine |
| --- | --- | --- |
| 0 | 0.8358 → 0.8919（+0.0561 ± 0.0115） | 0.7084 → 0.7932（+0.0848 ± 0.0135） |
| 1 | 0.9268 → 0.9008（−0.0260 ± 0.0066） | 0.8434 → 0.7860（−0.0574 ± 0.0092） |
| 2 | 0.9289 → 0.8967（−0.0321 ± 0.0065） | 0.8376 → 0.7828（−0.0548 ± 0.0111） |
| 平均 | 0.8972 → 0.8965 | 0.7965 → 0.7873 |
| 種の幅（最大−最小） | 0.093 → **0.009** | 0.135 → **0.010** |

- **種の幅は peace でも palm でも約10分の1になる。** cosine の種どうしの差は peace で ±0.009 以内、palm で ±0.011 以内で、どれも SE の2倍に届かない（`cos_s1-cos_s0` などの行）
- **平均は peace で変わらず、palm で −0.009。** 一定のレシピで崩れた種0は大きく戻り、良かった種1・2は下がる。cosine は、一定のレシピの良い種より低い位置に揃う
- 検証の BCE は3つの種すべてで cosine が低い（種0 0.2101 → 0.2063、種1 0.2080 → 0.2059、種2 0.2242 → 0.2236。`history_*.json`）。教師には近づくが、指はそれに連動しない（#47 と同じ傾向）

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| 種 | 一定 | cosine | 差 |
| --- | --- | --- | --- |
| 0 | 0.96938 | 0.97290 | +0.00352 ± 0.00043 |
| 1 | 0.97138 | 0.97335 | +0.00196 ± 0.00029 |
| 2 | 0.97195 | 0.97303 | +0.00108 ± 0.00022 |

- **3つの種すべてで上がり、3つとも学習前（0.97065）を上回る。** 種の幅も 0.0026 → 0.0005 に縮む
- 減ったのは FP（−0.10〜−0.18 ポイント）。FN は種1・2で少し増える（+0.04〜+0.06 ポイント）

## 判断

- #106 の目的（種の揺れを減らす）は達した。以後、selfie の生徒の比較は cosine のレシピを基準にする。種1本の差でも、種の幅（約0.01）より大きければ判定の材料になる
- `train/run.py` の既定は `constant` のまま。今までの run dir と同じ重みが出る
- cosine は指の平均を上げない。揃った位置（peace 約0.90、palm 約0.79）を上げるのは次の作業にする

## 再現

```
agent/train-mps --init selfie_segmenter --epochs 8 --batch 16 --lr 3e-4 --schedule cosine --flip --teacher teacher_e8zgg4k --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt --name sg_ft_e8_cos_ep4k_s0
# float16 に丸めた run dir を <名前>_f16 に作り（student.pt を .half().float()、history.json はコピー）、マスクを出す
.venv/bin/python -I train/predict.py ../.cache/train-out/sg_ft_e8_cos_ep4k_s0_f16 OUT hagrid data/hagrid_v1/select_peace_300.txt crop43
.venv/bin/python -I train/predict.py ../.cache/train-out/sg_ft_e8_cos_ep4k_s0_f16 ../.cache/zsg/ep_sg_ft_e8_cos_ep4k_s0_f16 ep data/easyportrait/ids_head1500.txt whole
PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 const_s0=DIR cos_s0=DIR … --json fingers_select_peace.json
.venv/bin/python -I bench/results/2026-12-01-selfie-cosine/ep_errors.py 0 1 2
```
