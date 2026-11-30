# 4周目: EP train を正解マスクで学習する（#47、#86）

3周目（`../2026-11-30-e8z-round3/`）では、生徒の EP の FP が周ごとに増えた。教師の、人の外側にはみ出す誤りを受け継いだと考え、EP train 1,000枚の分だけ教師マスクを正解マスク（クラス > 0 が人物）に替えた。HaGRID 9,000枚は `teacher_e8z2` のまま。ほかは mc_ft_e8zz と同じレシピ（mc_ft_e8zg）。マスクはすべてブラウザ（LiteRT.js、WebGPU）。

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| | FP | FN | 画像平均 IoU | multiclass との差 |
| --- | --- | --- | --- | --- |
| multiclass | 0.755% | 0.203% | 0.98007 | |
| e8z_s0 ＋ ズーム（今の候補） | 0.772% | 0.164% | 0.98030 | +0.00023 ± 0.00033 |
| e8zz_s0（3周目） | 0.819% | 0.144% | 0.97967 | −0.00040 ± 0.00037 |
| **e8zg_s0** | 0.615% | 0.235% | 0.98213 | **+0.00206 ± 0.00045** |
| **e8zg_s0 ＋ ズーム** | 0.621% | 0.233% | 0.98201 | **+0.00194 ± 0.00045** |

- FP は multiclass より −0.140% ± 0.015%。FN は +0.032% ± 0.018% 増えた
- 基準の3行は3周目の表と同じ値で、ハーネスが前と同じものを測っている
- EP train と EP test は同じ付け方の正解マスクなので、伸びの一部は EP の付け方（髪の境界など）を覚えた分かもしれない（推測。確かめていない）

## 指（選択用のセット）

| 指の生存率 | e8z_s0 ＋ ズーム（今の候補） | e8zz_s0 | **e8zg_s0** | **e8zg_s0 ＋ ズーム** |
| --- | --- | --- | --- | --- |
| select peace（1,462本） | 0.9740 | 0.9720 | 0.9795 | 0.9856 |
| select palm（1,533本） | 0.9256 | 0.9361 | 0.9419 | 0.9550 |

- e8zg_s0 は同じ種の3周目より peace +0.0075 ± 0.0026（12本増・1本減）、palm +0.0059 ± 0.0033（15・6）。EP の手は正解マスクの方が教師より丁寧に囲まれている、と考えている（推測）
- e8zg_s0 ＋ ズームは今の候補より peace +0.0116 ± 0.0036（18・1）、palm +0.0294 ± 0.0056（47・2）
- 遅延は測っていない。グラフは今の候補と同じ 181 テンソルで、重みだけが違う

## 判断

種0では、指と EP の両方で今の候補を上回った。候補の構成を替えるのは、種1で再現してからにする（2周目で種0だけの当たりを避けたのと同じ理由）。

## 再現

```
.venv/bin/python -I bench/results/2026-11-30-ep-gt/gt_masks.py   # teacher_e8z2gt を作る
agent/train-mps --init multiclass --epochs 8 --batch 16 --lr 1e-5 --flip --teacher teacher_e8z2gt --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name mc_ft_e8zg_s0
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e8zg_s0 models/mc_ft_e8zg_s0.tflite
# マスク: litert_masks.html#hagrid/select_peace_300/crop43/gpu/mc_ft_e8zg_s0（zoom も）、#ep/ids_head1500/whole/gpu/mc_ft_e8zg_s0（zoom も）
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 e8z_s0zoom=… e8zz_s0=… e8zg_s0=… e8zg_s0zoom=… --json select_peace_300.json
.venv/bin/python -I bench/results/2026-11-30-ep-gt/ep_errors.py
```

1エポック約 146 秒、8エポックで約20分。マスクは org の `.cache/zsel/`。
