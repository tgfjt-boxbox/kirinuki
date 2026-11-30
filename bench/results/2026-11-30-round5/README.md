# 5周目: e8zg_s0 ＋ ズームを教師にする（#47、#90）

4周目（`../2026-11-30-ep-gt/`）で候補を e8zg_s0 ＋ 2段のズームに替えた。5周目は、HaGRID 9,000枚の教師マスクをこの候補で作り直した（`teacher_e8zg`）。EP train 1,000枚は正解マスクのまま。ほかは mc_ft_e8zg と同じレシピ（mc_ft_e8zgg）。マスクはすべてブラウザ（LiteRT.js、WebGPU）。この回は種0だけ。

## 指（選択用のセット）

| 指の生存率 | e8zg_s0 | **e8zgg_s0** | e8zg_s0 ＋ ズーム（今の候補） | **e8zgg_s0 ＋ ズーム** |
| --- | --- | --- | --- | --- |
| select peace（1,462本） | 0.9795 | 0.9856 | 0.9856 | 0.9884 |
| select palm（1,533本） | 0.9419 | 0.9517 | 0.9550 | 0.9602 |

- 同じ種の4周目に対して、peace +0.0062 ± 0.0026（9本増・0本減）、palm +0.0098 ± 0.0029（16・1）
- ズームどうしでは、今の候補に対して peace +0.0027 ± 0.0017（5・1）、palm +0.0052 ± 0.0024（10・2）
- e8zgg_s0 は1回の経路だけで、今の候補（ズームあり）と peace は同じ値、palm は −0.0033 ± 0.0039

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| | FP | FN | 画像平均 IoU の multiclass との差 |
| --- | --- | --- | --- |
| e8zg_s0 ＋ ズーム（今の候補） | 0.621% | 0.233% | +0.00194 ± 0.00045 |
| e8zgg_s0 | 0.588% | 0.256% | +0.00216 ± 0.00045 |
| e8zgg_s0 ＋ ズーム | 0.593% | 0.254% | +0.00210 ± 0.00045 |

- 3周目で見た「周ごとに FP が増える」は、EP train を正解マスクにしてからは起きていない（0.621% → 0.593%）。FN は少し増えた（+0.021%）
- ズームどうしの IoU の差は +0.00017 ± 0.00008

## 判断

種0では、指と EP の両方で今の候補を上回った。候補を替えるのは、種1（学習中）で再現してからにする。2周目と4周目で、種0の伸びが種1では小さくなったのと同じ理由。

## 再現

```
# 教師マスク（9,000枚で約6分）
python3 -I bench/browser/serve_latency.py ../.cache/train-data/hagrid_teacher_e8zg_run.json --timeout 1500 --mask-dir ../.cache/train-data/hagrid_teacher_e8zg
agent/chrome-headless --dump-dom 'http://127.0.0.1:8765/bench/browser/litert_masks.html#hagrid/train_500/whole/zoom/mc_ft_e8zg_s0'
ln -s ep_train_teacher_e8z2gt ../.cache/train-data/ep_train_teacher_e8zg
agent/train-mps --init multiclass --epochs 8 --batch 16 --lr 1e-5 --flip --teacher teacher_e8zg --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name mc_ft_e8zgg_s0
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e8zgg_s0 models/mc_ft_e8zgg_s0.tflite
# マスク: litert_masks.html#hagrid/select_{peace,palm}_300/crop43/{gpu,zoom}/mc_ft_e8zgg_s0、#ep/ids_head1500/whole/{gpu,zoom}/mc_ft_e8zgg_s0
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 e8zg_s0=… e8zgg_s0=… e8zg_s0zoom=… e8zgg_s0zoom=… --json select_peace_300.json
.venv/bin/python -I bench/results/2026-11-30-round5/ep_errors.py
```

マスクは org の `.cache/zsel/`。教師の生成は誤り0、9,000枚中 6,332枚でズームがかかった（`hagrid_teacher_e8zg_run.json`）。
