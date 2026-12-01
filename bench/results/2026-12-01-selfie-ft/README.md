# selfie_segmenter の fine-tune、最初の1本（#69、#94）

`train/run.py --init selfie_segmenter` で、selfie_segmenter（0.25 MB、float16 の重み）を multiclass と同じ PyTorch の経路で学習できるようにした。教師は目標1の候補（e8zgg_s0 ＋ 2段のズーム）の HaGRID 9,000枚のマスク（`teacher_e8zgg`）、EP train 1,000枚は正解マスク。ほかは multiclass の fine-tune と同じレシピ（8エポック、batch 16、lr 1e-5、左右反転）。

## 変換の確かめ（#94）

- PyTorch で動かした selfie_segmenter と MediaPipe の confidence mask の差は、7枚で最大 5.4e-5、0.5 で二値化した一致率は 1.0000。入力は [0, 1]（[−1, 1] では一致率 0.948〜0.997）
- 学習0エポックで書き出した tflite は、元の `selfie_segmenter.tflite` とバイト単位で同じ。multiclass の既存の重み（mc_ft_e8zgg_s1 ほか2つ）の書き出しも、前と同じバイト列
- 学習は float32、書き出しで float16 に丸める。評価は丸めた重みで行う（下の値はすべて丸めた重み）。書き出した `sg_ft_e8_s0.tflite` を MediaPipe で動かした出力と、丸める前の重みの PyTorch の出力は、3枚で最大差 1.6e-2、一致率 0.9997 以上（`tflite_export.py` の照合）。丸めた重みの run dir（`sg_ft_e8_s0_f16`）を書き出すと、同じ tflite になる

## 指（HaGRID peace_300、1,422本、`paired.txt`）

| | 指の生存率 |
| --- | --- |
| selfie_segmenter（学習前） | 0.6596 |
| **sg_ft_e8_s0** | 0.7574 |
| multiclass（目標の下限） | 0.9093 |

- 学習前に対して +0.0977 ± 0.0168（188本増・49本減）
- multiclass にはまだ −0.1519 ± 0.0150 届かない
- 学習1エポック約20秒（MPS）。val の教師との一致率は 8エポック目でも上がり続けていた（0.9666 → 0.9679）。学習が足りていない可能性がある（推測）
- 評価の経路は `train/eval.sh`（PyTorch の 256×256 のマスク）。学習前の行は MediaPipe の selfie_segmenter と同じ生存率（0.6596）で、指ごとの差は 35本増・35本減

## 再現

```
agent/train-mps --init selfie_segmenter --epochs 8 --batch 16 --lr 1e-5 --flip --teacher teacher_e8zgg --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name sg_ft_e8_s0
# 重みを float16 に丸めた run dir を作る（student.pt の各値に .half().float()、history.json はそのまま）
train/eval.sh ../.cache/train-out/sg_ft_e8_s0_f16 ../.cache/eval-sg_ft_e8_s0_f16
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/sg_ft_e8_s0 models/sg_ft_e8_s0.tflite
MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python -I bench/results/2026-12-01-selfie-ft/paired.py
```

教師マスクは `litert_masks.html#hagrid/train_500/whole/zoom/mc_ft_e8zgg_s0` で作った（9,000枚、誤り0、6,256枚でズーム）。`ep_train_teacher_e8zgg` は `ep_train_teacher_e8z2gt` への symlink。
