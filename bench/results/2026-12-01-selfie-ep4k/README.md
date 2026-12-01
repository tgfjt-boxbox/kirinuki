# selfie_segmenter の生徒: EP の学習画像を 4,000枚に（#69、#104）

#100 では、selfie の生徒の EP 先頭 1,500枚の IoU が、3つの種すべてで学習前より下がった。学習データの EP train を 1,000枚から 4,000枚（正解マスク、`gt_masks.py` で教師 `teacher_e8zgg4k` を作った。先頭 1,000枚は今までのものと同じ）に増やした。ほかは #100 と同じ（lr 3e-4、8エポック、種0〜2）。評価は float16 に丸めた重みで、PyTorch の経路。表の ± は標準誤差（指は画像ごとにまとめた対の SE）。

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| 種 | EP 1,000枚の IoU | EP 4,000枚の IoU | 差 |
| --- | --- | --- | --- |
| 0 | 0.96747 | 0.96938 | +0.00191 ± 0.00053 |
| 1 | 0.96696 | 0.97138 | +0.00443 ± 0.00045 |
| 2 | 0.96893 | 0.97195 | +0.00302 ± 0.00049 |

- **3つの種すべてで上がる。** 種1と種2は学習前（0.97065）を上回る。multiclass（ブラウザ、0.98007）にはまだ遠い
- 減ったのは種0と種1では FP、種2では FN。種ごとに配分が違う

## 指（選択用のセット、`fingers_select_*.txt`）

| 種 | select_peace 1,000枚 → 4,000枚 | select_palm 1,000枚 → 4,000枚 |
| --- | --- | --- |
| 0 | 0.9207 → 0.8358（−0.0848 ± 0.0125） | 0.8193 → 0.7084（−0.1109 ± 0.0145） |
| 1 | 0.8919 → 0.9268（+0.0349 ± 0.0080） | 0.8037 → 0.8434（+0.0398 ± 0.0105） |
| 2 | 0.9350 → 0.9289（−0.0062 ± 0.0049） | 0.8389 → 0.8376（−0.0013 ± 0.0093） |
| 平均 | 0.9159 → 0.8972 | 0.8206 → 0.7965 |

- **指は種で向きが割れる。** 種0は大きく落ち、種1は上がり、種2は変わらない。平均の低下はほぼ種0の1本による
- 種0の落ち方は、EP 1,000枚のレシピの種どうしの幅（peace 0.892〜0.935）より大きい。学習が種によって指を失う方向へ外れることがある（推測）

## 判断

- EP 4,000枚で、EP の IoU は3つの種すべてで上がった。指は種0で崩れたので、既定のレシピはまだ替えない
- 指の揺れの大きさは、どの変更を評価するときにも判定を邪魔する。次は揺れそのものを減らす（学習率を後半で下げる、エポックの重みの平均など）

## 再現

```
.venv/bin/python -I scripts/fetch_easyportrait_train.py 4000 --workers 24   # data/easyportrait_train/ids_4000.txt
.venv/bin/python -I bench/results/2026-12-01-selfie-ep4k/gt_masks.py
agent/train-mps --init selfie_segmenter --epochs 8 --batch 16 --lr 3e-4 --flip --teacher teacher_e8zgg4k --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt --name sg_ft_e8_lr3e4_ep4k_s0
# float16 に丸めた run dir を <名前>_f16 に作り、train/predict.py で EP 先頭 1,500枚（../.cache/zsg/ep_<名前>_f16）と select_*_300 のマスクを出す
.venv/bin/python -I bench/results/2026-12-01-selfie-ep4k/ep_errors.py ep4k_s0:s0 ep4k_s1:s1 ep4k_s2:s2
```
