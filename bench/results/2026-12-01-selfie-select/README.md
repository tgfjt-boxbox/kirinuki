# selfie_segmenter の生徒: 選択用のセット・種・lr 1e-3（#69、#100）

#98 では学習率 3e-4 を報告用の peace_300 で選んだ。ここでは選択用のセット（select_peace_300、select_palm_300）で、学習率と種を確かめた。レシピは #98 と同じ（8エポック、batch 16、左右反転、教師 `teacher_e8zgg`）。評価は float16 に丸めた重みで、PyTorch の経路（`train/predict.py` の 256×256 のマスク）。

## 指（`fingers_select_peace.txt`、`fingers_select_palm.txt`）

| | select_peace（1,462本） | select_palm（1,533本） |
| --- | --- | --- |
| multiclass（ブラウザの経路、参考） | 0.9090 | 0.7997 |
| lr 1e-4 種0 | 0.8974 | 0.7860 |
| lr 3e-4 種0 | 0.9207 | 0.8193 |
| lr 3e-4 種1 | 0.8919 | 0.8037 |
| lr 3e-4 種2 | 0.9350 | 0.8389 |
| lr 3e-4 種0〜2 の平均 | 0.9159 | 0.8206 |
| lr 1e-3 種0 | 0.8119 | 0.6549 |

- **lr 3e-4 は選択用のセットでも 1e-4 より良い。** 種0どうしで peace −0.0233 ± 0.0075、palm −0.0333 ± 0.0093（1e-4 − 3e-4）
- **lr 1e-3 は大きく悪い。** 3e-4 との差は peace −0.1088 ± 0.0152、palm −0.1644 ± 0.0170。val の一致率も 0.9701 で、同じ val の分け方の 3e-4 種0（0.9748）より低い
- **種の揺れが大きい。** lr 3e-4 の3つの種の幅は peace 0.892〜0.935、palm 0.804〜0.839。種2 − 種1 は peace +0.0431 ± 0.0082 で、学習率 1e-4 と 3e-4 の差より大きい。1つの種で 0.02 前後の改善を判定すると、種の当たり外れを測る恐れがある
- multiclass との差は、3つの種のどれも ±2 SE の中か、それに近い（peace −0.017〜+0.026、palm +0.004〜+0.039、SE はどれも 0.015〜0.019）。2 SE をわずかに超えるのは palm の種2（+0.0391 ± 0.0186）だけ。「multiclass 並み」は言えるが、「上回る」は言えない。multiclass の行は経路が違う（ブラウザ）ので、厳密な比較ではない

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| | FP | FN | 画像平均 IoU | 学習前との IoU の差 |
| --- | --- | --- | --- | --- |
| multiclass（ブラウザ、参考） | 0.755% | 0.203% | 0.98007 | |
| selfie_segmenter（学習前） | 1.120% | 0.276% | 0.97065 | |
| lr 3e-4 種0 | 1.151% | 0.385% | 0.96747 | −0.00318 ± 0.00064 |
| lr 3e-4 種1 | 1.225% | 0.338% | 0.96696 | −0.00370 ± 0.00060 |
| lr 3e-4 種2 | 0.922% | 0.541% | 0.96893 | −0.00172 ± 0.00063 |

- 3つの種のどれも、学習前より IoU が下がる。FN（人の取りこぼし）はどれも増えた（+0.06〜+0.27%）
- FP と FN の配分は種ごとに違う。種2は FP が学習前より −0.20% 減り、FN が +0.27% 増えた。指が最も多く残った種2は、EP では FP が最も少ない。EP でマスクが太っていないので、指の伸びはマスク全体を太らせたことでは説明しにくい（推測。HaGRID の上での太り方は測っていない）
- multiclass の 0.980 との差（約 −0.01）は、#69 の条件（EP の IoU）を満たすうえで、指より大きな課題になる

## 再現

```
agent/train-mps --init selfie_segmenter --epochs 8 --batch 16 --lr 3e-4 --flip --teacher teacher_e8zgg --seed 1 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name sg_ft_e8_lr3e4_s1
# 種2は --seed 2、lr 1e-3 は --lr 1e-3 --seed 0。重みを float16 に丸めた run dir（student.pt の各値に .half().float()、history.json はコピー）を <名前>_f16 に作る
.venv/bin/python -I train/predict.py ../.cache/train-out/sg_ft_e8_lr3e4_s1_f16 OUT hagrid data/hagrid_v1/select_peace_300.txt crop43
PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 multiclass=../.cache/zsel/peace_selfie_multiclass_256x256 lr3e4_s1=OUT …
.venv/bin/python -I train/predict.py ../.cache/train-out/sg_ft_e8_lr3e4_s1_f16 ../.cache/zsg/ep_sg_ft_e8_lr3e4_s1_f16 ep data/easyportrait/ids_head1500.txt whole
.venv/bin/python -I bench/results/2026-12-01-selfie-select/ep_errors.py
```
