# selfie_segmenter の生徒: 学習率（#69、#98）

#94 の最初の生徒（lr 1e-5）は val の一致率が8エポック目でも上がり続けていた。学習率だけを変えた。ほかは同じレシピ（8エポック、batch 16、左右反転、教師 `teacher_e8zgg`、種0）。評価は float16 に丸めた重みで、`train/eval.sh` の経路（PyTorch の 256×256 のマスク）。

## 指（HaGRID peace_300、1,422本、`paired.txt`）

| | 指の生存率 | 学習前との差 |
| --- | --- | --- |
| selfie_segmenter（学習前） | 0.6596 | |
| lr 1e-5（#94） | 0.7574 | +0.0977 ± 0.0168 |
| lr 1e-4 | 0.8790 | +0.2194 ± 0.0197（332本増・20本減） |
| **lr 3e-4** | 0.9100 | +0.2504 ± 0.0211（374・18） |
| multiclass（MediaPipe） | 0.9093 | |

- lr 3e-4 は multiclass と差がない（+0.0007 ± 0.0125、81本増・80本減）
- **注意: 学習率は報告用の peace_300 で選んだ。** 選択用のセット（select_*_300）、palm、種1で確かめるまで、この値は楽観寄り（推測）

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| | FP | FN | 画像平均 IoU |
| --- | --- | --- | --- |
| multiclass（ブラウザ、参考） | 0.755% | 0.203% | 0.98007 |
| selfie_segmenter（学習前） | 1.120% | 0.276% | 0.97065 |
| lr 3e-4 | 1.151% | 0.385% | 0.96747 |

- FP はほぼ変わらない。指の伸びは、マスク全体を太らせたことでは説明できない
- IoU は学習前より −0.00318 ± 0.00064 下がった。主に FN（人の取りこぼし）が +0.11% 増えた分
- multiclass の行はブラウザの経路で、ほかの2行（PyTorch の経路）と経路が違う。比べるのは同じ経路どうし

## 再現

```
agent/train-mps --init selfie_segmenter --epochs 8 --batch 16 --lr 3e-4 --flip --teacher teacher_e8zgg --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name sg_ft_e8_lr3e4_s0
# 重みを float16 に丸めた run dir（student.pt の各値に .half().float()）を作って
train/eval.sh ../.cache/train-out/sg_ft_e8_lr3e4_s0_f16 ../.cache/eval-sg_ft_e8_lr3e4_s0_f16
.venv/bin/python -I train/predict.py ../.cache/train-out/sg_ft_e8_lr3e4_s0_f16 ../.cache/zsg/ep_sg_ft_e8_lr3e4_s0_f16 ep data/easyportrait/ids_head1500.txt whole
MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python -I bench/results/2026-12-01-selfie-lr/paired.py
.venv/bin/python -I bench/results/2026-12-01-selfie-lr/ep_errors.py
```
