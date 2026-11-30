# 3周目: e8z_s0 ＋ ズームを教師にした生徒（#47、#84）

教師を `teacher_e8z2`（mc_ft_e8z_s0 ＋ 2段のズーム。選択用のセットで 0.9740 / 0.9256）に替え、ほかは mc_ft_e8z と同じレシピで種0・1を学習した（mc_ft_e8zz）。マスクはすべてブラウザ（LiteRT.js、WebGPU）。

## 指（選択用のセット）

| 指の生存率 | e8z_s0 | e8z_s1 | e8z_s0 ＋ ズーム（今の候補・教師） | **e8zz_s0** | **e8zz_s1** | e8zz_s0 ＋ ズーム |
| --- | --- | --- | --- | --- | --- | --- |
| select peace（1,462本） | 0.9644 | 0.9617 | 0.9740 | 0.9720 | 0.9720 | 0.9802 |
| select palm（1,533本） | 0.9126 | 0.9061 | 0.9256 | 0.9361 | 0.9341 | 0.9439 |

- 同じ種の2周目との差: 種0 +0.0075 ± 0.0038 / +0.0235 ± 0.0049、種1 +0.0103 ± 0.0028 / +0.0280 ± 0.0058。減った指は種0で4本、種1で5本
- 種0と種1の差は peace 0 ± 0.0026、palm −0.0020 ± 0.0020。2周目の種の幅（peace 0.947〜0.964、`../2026-11-30-e8z-seeds/`）はほぼ消えた
- ズームなしで、ズームをかけた教師と peace は同じ（−0.0021 ± 0.0037）、palm は上（+0.0104 ± 0.0058）
- e8zz_s0 ＋ ズームは今の候補より peace +0.0062 ± 0.0030、palm +0.0183 ± 0.0059

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| | FP | FN | 画像平均 IoU | multiclass との差 |
| --- | --- | --- | --- | --- |
| multiclass | 0.755% | 0.203% | 0.98007 | |
| e8z_s0 ＋ ズーム（今の候補） | 0.772% | 0.164% | 0.98030 | +0.00023 ± 0.00033 |
| e8zz_s0 | 0.819% | 0.144% | 0.97967 | −0.00040 ± 0.00037 |
| e8zz_s1 | 0.826% | 0.142% | 0.97959 | −0.00048 ± 0.00037 |
| e8zz_s0 ＋ ズーム | 0.827% | 0.141% | 0.97951 | −0.00056 ± 0.00038 |

- 周を重ねるごとに FP が増える（0.755% → 0.765%（e8z_s0）→ 0.819%）。生徒は教師の、人の外側に広がる誤りも受け継ぐ
- 2つの種とも、合格条件「EasyPortrait の人物 IoU が基準を下回らない」を点推定で割る

## 判断

候補の構成（e8z_s0 ＋ ズーム）は替えない。指は2つの種で伸びたが、EP の条件を点推定で割り、その原因（FP の増加）が2つの種で同じだった。

## 再現

```
agent/train-mps --init multiclass --epochs 8 --batch 16 --lr 1e-5 --flip --teacher teacher_e8z2 --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name mc_ft_e8zz_s0
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e8zz_s0 models/mc_ft_e8zz_s0.tflite
# マスク: litert_masks.html#hagrid/select_peace_300/crop43/gpu/mc_ft_e8zz_s0（zoom も）、#ep/ids_head1500/whole/gpu/mc_ft_e8zz_s0
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 e8z_s0=… e8z_s1=… e8z_s0zoom=… e8zz_s0=… e8zz_s1=… --json select_peace_300.json
.venv/bin/python -I bench/results/2026-11-30-e8z-round3/ep_errors.py
```

1エポック約 147 秒（この回の学習ログ、2つの種とも）、8エポックで約20分。マスクは org の `.cache/zsel/`。
