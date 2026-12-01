# selfie_segmenter の生徒: cosine の最大の学習率を 1e-3 に上げる（#108）

#106 で、学習率を cosine で 0 まで下げると、指の種の幅は約 0.01 に縮んだ。ただし揃った位置（select_peace 約0.90、select_palm 約0.79）は、一定の lr の良い種より低かった。ここでは cosine の最大の学習率を 3e-4 から 1e-3 に上げた。ほかは #106 と同じ（教師 `teacher_e8zgg4k`、HaGRID 9,000枚＋EP train 4,000枚、8エポック、batch 16、左右反転、種0〜2）。評価は float16 に丸めた重みで、PyTorch の経路（`train/predict.py` の 256×256 のマスク）。± は標準誤差（指は画像ごとにまとめた対の SE、EP は画像ごとの対の SE）。

## 指（選択用のセット、`fingers_select_*.txt`）

| 種 | select_peace 3e-4 → 1e-3 | select_palm 3e-4 → 1e-3 |
| --- | --- | --- |
| 0 | 0.8919 → 0.9323（+0.0404 ± 0.0080） | 0.7932 → 0.8402（+0.0470 ± 0.0094） |
| 1 | 0.9008 → 0.9337（+0.0328 ± 0.0090） | 0.7860 → 0.8558（+0.0698 ± 0.0107） |
| 2 | 0.8967 → 0.9104（+0.0137 ± 0.0071） | 0.7828 → 0.8154（+0.0326 ± 0.0093） |
| 平均 | 0.8965 → **0.9255** | 0.7873 → **0.8371** |
| 種の幅（最大−最小） | 0.009 → 0.023 | 0.010 → 0.040 |

- **3つの種すべてで、peace でも palm でも上がる。** 種2の peace（+0.0137 ± 0.0071）を除き、どれも SE の3倍を超える
- 平均は、一定の lr 3e-4 のレシピ（#104、peace 0.8972、palm 0.7965）も上回る。一定のレシピの最良の種（peace 0.9289、palm 0.8434）とほぼ同じ位置
- 種の幅は広がる。種2が peace・palm とも低い（種0との差 −0.0219 ± 0.0067、−0.0248 ± 0.0082）。それでも一定のレシピの幅（0.093、0.135）の3分の1以下

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| 種 | 3e-4 | 1e-3 | 差 |
| --- | --- | --- | --- |
| 0 | 0.97290 | 0.97328 | +0.00037 ± 0.00024 |
| 1 | 0.97335 | 0.97299 | −0.00035 ± 0.00026 |
| 2 | 0.97303 | 0.97303 | +0.00000 ± 0.00026 |

- **EP の IoU は変わらない**（平均 0.97309 → 0.97310）。どの種の差も SE の2倍に届かない

## 判断

- selfie の生徒のレシピを cosine 1e-3 にする。指が3つの種すべてで上がり、EP は変わらない
- 種の幅は約 0.01 から 0.02〜0.04 に広がった。以後、このレシピとの比較で種1本の差が 0.04 より小さいときは、種をそろえて確かめる
- 検証の BCE は種0〜2で 0.2060、0.2039、0.2223 と、3e-4（0.2063、0.2059、0.2236）より少し低い。今回は教師に近づいても指は消えていない

## 再現

```
agent/train-mps --init selfie_segmenter --epochs 8 --batch 16 --lr 1e-3 --schedule cosine --flip --teacher teacher_e8zgg4k --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt --name sg_ft_e8_cos1e3_ep4k_s0
# float16 に丸めた run dir を <名前>_f16 に作り（student.pt を .half().float()、history.json はコピー）、マスクを出す
.venv/bin/python -I train/predict.py ../.cache/train-out/sg_ft_e8_cos1e3_ep4k_s0_f16 OUT hagrid data/hagrid_v1/select_peace_300.txt crop43
.venv/bin/python -I train/predict.py ../.cache/train-out/sg_ft_e8_cos1e3_ep4k_s0_f16 ../.cache/zsg/ep_sg_ft_e8_cos1e3_ep4k_s0_f16 ep data/easyportrait/ids_head1500.txt whole
PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 lr3e4_s0=DIR lr1e3_s0=DIR … --json fingers_select_peace.json
.venv/bin/python -I bench/results/2026-12-01-selfie-cos-lr/ep_errors.py 0 1 2
```
