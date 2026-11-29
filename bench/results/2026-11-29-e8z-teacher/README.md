# 教師を mc_ft_e8 ＋ ズームに替えた2周目の fine-tune（#47）

mc_ft_e8 は、multiclass ＋ 2段のズームの教師マスクで multiclass を8エポック追加学習したモデル。その mc_ft_e8 に2段のズームをかけると、教師より指を残す（peace 0.9641、教師は 0.9388）。そこで mc_ft_e8 ＋ ズームを新しい教師にし、ほかは同じレシピ（multiclass から、8エポック、lr 1e-5、反転あり、種0、HaGRID 9,000枚＋EP train 1,000枚）で学習し直した。生徒は1回の経路で動き、グラフは multiclass と同じ。

選ぶのは選択用のセット（#78）、報告は評価セット。すべてブラウザ（LiteRT.js、WebGPU）のマスク。

## 結果

| 指の生存率 | multiclass | mc_ft_e8 種0 | 教師（e8 ＋ ズーム） | **mc_ft_e8z_s0** |
| --- | --- | --- | --- | --- |
| select_peace_300（1,462本） | 0.9090 | 0.9466 | 0.9596 | **0.9644** |
| select_palm_300（1,533本） | 0.7997 | 0.8721 | 0.8937 | **0.9126** |
| peace_300（評価、1,422本） | 0.9093 | 0.9529 | 0.9641 | **0.9719** |
| palm_300（評価、1,554本） | 0.8172 | 0.8996 | 0.9163 | **0.9318** |

| 対の差（± は画像を単位にした標準誤差） | select peace | select palm | 評価 peace | 評価 palm |
| --- | --- | --- | --- | --- |
| e8z_s0 − mc_ft_e8 種0 | +0.0178 ± 0.0040（26本増・0本減） | +0.0404 ± 0.0066（63・1） | +0.0190 ± 0.0048（29・2） | +0.0322 ± 0.0050（50・0） |
| e8z_s0 − 教師 | +0.0048 ± 0.0044 | +0.0189 ± 0.0066 | +0.0077 ± 0.0040 | +0.0154 ± 0.0046 |

- **同じ種の e8 より、4つのセットすべてで標準誤差の約4〜6倍上がった**（評価 peace が 3.99 倍で最小）。減った指は合わせて3本
- **ズームなしで教師に並ぶか上回る**。palm は選択用のセットでも評価セットでも有意に上。1周目（教師 0.9388 → 生徒 0.9529）と同じ形
- 種は0の1つだけ。#47 の種の幅（peace で 0.934〜0.953）より差は大きいが、種1・2で確かめるまでは「このレシピの値」とは言わない

## 確かめたこと

- **太っただけではない**（`fattening.txt`、select_peace_300）。手の箱の中で人物とした面積は multiclass に対して +0.038。multiclass を 8 px 膨張させても指は 0.9384 で、面積は +0.214 増える。ただし指のすぐ外の帯は e8 より多く人物にしている（+0.036 と +0.022、教師は +0.028）
- **EP の人物は悪くならない**（`ep_errors.txt`、EP 先頭 1,500枚、正解あり）。画像平均 IoU 0.98041（multiclass との差 +0.00034 ± 0.00033）。背景を人物とした画素 +0.010%（± 0.010）、人物を落とした画素 −0.035%（± 0.014）
- 遅延は測っていない。書き出したグラフは multiclass・mc_ft_e8 と同じ 181 テンソルで、重みだけが違う（推測: 遅延も同じ）

## 再現

```
# 教師マスク（9,000枚で約5分、1,000枚で約1分）
python3 -I bench/browser/serve_latency.py RUN.json --mask-dir ../.cache/train-data/hagrid_teacher_e8z --timeout 1500   # と chrome-headless …/litert_masks.html#hagrid/train_500/whole/zoom/mc_ft_e8
python3 -I bench/browser/serve_latency.py RUN.json --mask-dir ../.cache/train-data/ep_train_teacher_e8z --timeout 1500 # と chrome-headless …/litert_masks.html#ep_train/ids_1000/whole/zoom/mc_ft_e8
# 学習（1エポック約148秒）
agent/train-mps --init multiclass --epochs 8 --batch 16 --lr 1e-5 --flip --seed 0 --teacher teacher_e8z --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name mc_ft_e8z_s0
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e8z_s0 models/mc_ft_e8z_s0.tflite
# 指
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 base=DIR e8s0=DIR … e8z_s0=DIR --json select_peace_300.json
```

マスクは org の `.cache/zsel/`（選択用のセット）と `.cache/ze8z/`（評価セットと EP）にある。`ep_errors.py` と `fattening.py` は `results/2026-11-29-mc-ft-e8/` のものの置き場の行だけを替えた。
