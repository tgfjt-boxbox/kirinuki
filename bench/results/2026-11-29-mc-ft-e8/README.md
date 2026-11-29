# multiclass の 8エポック fine-tune（mc_ft_e8）を目標1の候補として確かめる（#47）

mc_ft_e8 は `selfie_multiclass_256x256` を2段のズームの教師マスクで8エポック追加学習したモデル（lr 1e-5、反転あり、HaGRID 9,000枚＋EP train 1,000枚）。グラフは multiclass と同じで、重みだけが違う。すべてブラウザ（LiteRT.js、WebGPU、1回の経路 `gpu`）の値。

## 結果

| | multiclass | mc_ft_e8（種0） | mc_ft_e8s1（種1） |
| --- | --- | --- | --- |
| peace 300 の指の生存率（1,422本） | 0.9093 | **0.9529**（+0.0436 ± 0.0074） | 0.9437（+0.0345 ± 0.0075） |
| palm 300 の指の生存率（1,554本） | 0.8172 | **0.8996**（+0.0824 ± 0.0099） | 0.8726（+0.0553 ± 0.0088） |
| EP 4,000枚の dataset IoU | 0.9811 | 0.9811（画像ごとの差 −0.00005 ± 0.00015。下がった画像 3,021枚、上がった画像 979枚） | — |
| EP 4,000枚の Boundary F | 0.8680 | 0.8673 | — |
| EP 先頭 1,500枚の画像平均 IoU | 0.98007 | 0.98013 | 0.98004 |
| 合成込み p95（office-peace、static、4回） | 4.1 ms | 4.1〜4.2 ms | — |

± は画像を単位にした対の差の標準誤差。比べる相手の2段のズーム（教師）は peace 0.9388、palm 0.8565。

## 確かめたこと

- **太っただけではない**（`fattening.txt`）。multiclass のマスクを一様に 8 px 膨張させると指は 0.9529 に届くが、手のまわりで人物とした面積が +0.22 増える。e8 の増え方は +0.020 で、1 px の膨張（指 0.9198）より小さい。ただし指のすぐ外側の帯は、教師の約3倍（+0.016 と +0.006）人物にしている
- **正解のある EP で、拾った分が誤りより大きい**（`ep_errors.txt`）。背景を人物とした画素は +0.015%（± 0.008）、人物を落とした画素は −0.026%（± 0.009）。種1は +0.028%（± 0.008）と −0.033%（± 0.009）で、背景の誤りは有意に増えている
- **種を変えても伸びは再現する**（`seeds.txt`）。ただし種1は種0より peace で −0.009（± 0.004）、palm で −0.027（± 0.005）低い。8エポックのレシピの値は、種によって peace 0.944〜0.953 の幅がある
- **遅延は変わらない**（`latency_*.json`）。グラフが同じなので、予想どおり。目標の 8 ms に対して余裕がある
- 教師より指を残す理由は分かっていない（推測: 教師の誤りは画像ごとにばらつき、生徒はその平均を学ぶので、教師が落とした指の一部を戻す）

## 再現

```
agent/train-mps --init multiclass --epochs 8 --batch 16 --lr 1e-5 --flip --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name mc_ft_e8
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e8 models/mc_ft_e8.tflite
python3 -I bench/browser/serve_latency.py OUT.json --mask-dir DIR    # と chrome-headless …/litert_masks.html#hagrid/peace_300/crop43/gpu/mc_ft_e8
python3 -I bench/browser/serve_latency.py OUT.json                   # と chrome-headless …/litert.html#static/3/f16/mc_ft_e8
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/results/2026-11-29-mc-ft-e8/seeds.py
```

`seeds.py`、`fattening.py`、`ep_errors.py` は org の `.cache/` にあるマスクを読む。EP 4,000枚はブラウザが20分の上限で止まるので、1,500・1,500・1,000枚に分けて流し、`eval_person_iou.py --masks` で評価した（`ep4000.json`）。
