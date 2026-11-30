# 教師を e8 ＋ ズームに替えた学習の種1・2（#47）

mc_ft_e8z（教師 `teacher_e8z`、ほかは mc_ft_e8 と同じレシピ）を種1・2で学習し、種0（#80）の伸びが再現するかを見た。選ぶのは選択用のセット（#78）。すべてブラウザ（LiteRT.js、WebGPU）のマスク。

## 結果（選択用のセット）

| 指の生存率 | 種0 | 種1 | 種2 | 3つの平均 |
| --- | --- | --- | --- | --- |
| mc_ft_e8 peace / palm | 0.9466 / 0.8721 | 0.9350 / 0.8545 | 0.9254 / 0.8480 | 0.9357 / 0.8582 |
| **mc_ft_e8z** peace / palm | 0.9644 / 0.9126 | 0.9617 / 0.9061 | 0.9473 / 0.8741 | **0.9578 / 0.8976** |
| 同じ種の差 peace | +0.0178 ± 0.0040 | +0.0267 ± 0.0051 | +0.0219 ± 0.0046 | +0.0221 |
| 同じ種の差 palm | +0.0404 ± 0.0066 | +0.0515 ± 0.0073 | +0.0261 ± 0.0056 | +0.0394 |

- **3つの種すべてで、同じ種の e8 を標準誤差の4倍以上上回った**。教師を替えた伸びは種0だけの当たりではない
- 種の幅は残る（peace 0.947〜0.964）。種2は e8 種0 と同じくらい（+0.0007 ± 0.0036）

## 候補の構成を e8z_s0 ＋ ズームに替える

| | 今の候補（e8 種0 ＋ ズーム） | e8z_s0 ＋ ズーム | 差 |
| --- | --- | --- | --- |
| select peace（1,462本） | 0.9596 | 0.9740 | +0.0144 ± 0.0041（22本増・1本減） |
| select palm（1,533本） | 0.8937 | 0.9256 | +0.0320 ± 0.0061（51本増・2本減） |
| EP 先頭 1,500枚の画像平均 IoU | 0.97995 | 0.98030 | multiclass との差は −0.00012 ± 0.00026 → +0.00023 ± 0.00033 |
| 合成込み p95（ズームを毎フレーム強制、5回） | 6.6〜6.7 ms | 6.6〜6.7 ms | 同じ（グラフは同じ 181 テンソル） |

- e8z_s0 にズームをかけると、さらに peace +0.0096 ± 0.0039（14本増・0本減）、palm +0.0130 ± 0.0049（20本増・0本減）
- 評価セットの6つの手の形の表は `../2026-11-30-shape-table/`（peace 0.9747、palm 0.9402、ほかの4つも multiclass より上）
- 種0を選んだのは選択用のセット。評価セットでは選んでいない

## 再現

```
agent/train-mps --init multiclass --epochs 8 --batch 16 --lr 1e-5 --flip --teacher teacher_e8z --seed 1 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name mc_ft_e8z_s1
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e8z_s1 models/mc_ft_e8z_s1.tflite
# マスク: litert_masks.html#hagrid/select_peace_300/crop43/gpu/mc_ft_e8z_s1（zoom も同じ）、EP は #ep/ids_head1500/whole/zoom/mc_ft_e8z_s0
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 base=… e8s0=… e8s1=… e8s2=… e8s0zoom=… e8z_s0=… e8z_s1=… e8z_s2=… --json select_peace_300.json
# 遅延: litert.html#small/5/f16/mc_ft_e8z_s0（latency.json は ema_boxes を除いたもの）
```

種1・2を並べて学習すると、1エポック約 271〜287 秒（1つだけなら約 148 秒）で、速くならなかった。マスクは org の `.cache/zsel/`。
