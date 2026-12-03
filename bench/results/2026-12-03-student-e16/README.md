# 生徒の学習を 16エポックにする（#151、途中）

#147 のレシピ（教師 `teacher_e8z4k`）のエポックを 8 から 16 にした。cosine なので、学習率の下がり方も長くなる。種 0/1 だけ。種2はまだ。

```
agent/train-mps --init selfie_segmenter --epochs 16 --batch 16 --lr 1e-3 --schedule cosine --flip --hard-targets \
  --teacher teacher_e8z4k --seed N --name sg_ft_e16_cos1e3_hard_e8z_sN \
  --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_4000.txt
```

マスクは `litert_masks.html#hagrid/<peace_300|palm_300>/crop43/gpu/sg_ft_e16_cos1e3_hard_e8z_sN`。4本とも errors 0。表は `run.sh ORG OUT_DIR` で出し直せる（マスクと正解は公開しない org の `.cache/` にある）。

## 人の正解（33枚）

16エポック − 8エポック（同じ種どうしの対の差 ± 画像単位の SE）:

| 種 | iou | boundary_f | soft_error |
| --- | --- | --- | --- |
| 0 | −0.0031 ± 0.0068 | +0.0094 ± 0.0066 | −0.0078 ± 0.0045 |
| 1 | +0.0222 ± 0.0122 | +0.0098 ± 0.0194 | −0.0226 ± 0.0086 |

boundary_f と soft_error は2つの種とも良い向き。SE の2倍を超えるのは種1の soft_error だけ。

## 指の生存率

| | peace_300 | palm_300 |
| --- | --- | --- |
| 8エポック（種 0/1） | 0.9107 / 0.9079 | 0.8192 / 0.8250 |
| 16エポック（種 0/1） | 0.9248 / 0.9346 | 0.8288 / 0.8385 |
| 差 | +0.014 ± 0.006 / +0.027 ± 0.006 | +0.010 ± 0.011 / +0.014 ± 0.008 |

## 判断

まだ決めない。良い向きだが、種は2つで、SE の2倍を超えるのは一部だけ。種2と EasyPortrait を足してから、今の生徒を16エポックに替えるかを決める。
