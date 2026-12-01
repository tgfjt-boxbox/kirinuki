# 5周目: e8zg_s0 ＋ ズームを教師にする（#47、#90）

4周目（`../2026-11-30-ep-gt/`）で候補を e8zg_s0 ＋ 2段のズームに替えた。5周目は、HaGRID 9,000枚の教師マスクをこの候補で作り直した（`teacher_e8zg`）。EP train 1,000枚は正解マスクのまま。ほかは mc_ft_e8zg と同じレシピ（mc_ft_e8zgg）。マスクはすべてブラウザ（LiteRT.js、WebGPU）。種0は #90、種1・遅延・手の形の表は #92。

## 指（選択用のセット）

| 指の生存率 | e8zg_s0 | **e8zgg_s0** | e8zg_s0 ＋ ズーム（今の候補） | **e8zgg_s0 ＋ ズーム** |
| --- | --- | --- | --- | --- |
| select peace（1,462本） | 0.9795 | 0.9856 | 0.9856 | 0.9884 |
| select palm（1,533本） | 0.9419 | 0.9517 | 0.9550 | 0.9602 |

- 同じ種の4周目に対して、peace +0.0062 ± 0.0026（9本増・0本減）、palm +0.0098 ± 0.0029（16・1）
- ズームどうしでは、今の候補に対して peace +0.0027 ± 0.0017（5・1）、palm +0.0052 ± 0.0024（10・2）
- e8zgg_s0 は1回の経路だけで、今の候補（ズームあり）と peace は同じ値、palm は −0.0033 ± 0.0039

### 種1（#92、`select_*_300_s1.json`）

| 指の生存率 | e8zg_s1 | **e8zgg_s1** | **e8zgg_s1 ＋ ズーム** |
| --- | --- | --- | --- |
| select peace | 0.9747 | 0.9829 | 0.9863 |
| select palm | 0.9348 | 0.9452 | 0.9537 |

- 同じ種の4周目に対して、peace +0.0082 ± 0.0030（12本増・0本減）、palm +0.0104 ± 0.0036（19・3）。周の伸びは2つの種で再現した
- ただし今の候補（e8zg_s0 ＋ ズーム）に対しては、e8zgg_s1 ＋ ズームは peace +0.0007 ± 0.0025、palm −0.0013 ± 0.0023 で差がない。種0は今の候補より上（peace +0.0027 ± 0.0017、palm +0.0052 ± 0.0024）。種の幅は palm で 0.0065 ± 0.0030 残る

## 背景（EP 先頭 1,500枚、`ep_errors.txt`）

| | FP | FN | 画像平均 IoU の multiclass との差 |
| --- | --- | --- | --- |
| e8zg_s0 ＋ ズーム（今の候補） | 0.621% | 0.233% | +0.00194 ± 0.00045 |
| e8zgg_s0 | 0.588% | 0.256% | +0.00216 ± 0.00045 |
| e8zgg_s0 ＋ ズーム | 0.593% | 0.254% | +0.00210 ± 0.00045 |
| e8zg_s1 | 0.595% | 0.227% | +0.00270 ± 0.00039 |
| e8zgg_s1 | 0.590% | 0.247% | +0.00240 ± 0.00042 |
| e8zgg_s1 ＋ ズーム | 0.596% | 0.244% | +0.00231 ± 0.00043 |

- 3周目で見た「周ごとに FP が増える」は、EP train を正解マスクにしてからは起きていない（0.621% → 0.593%）。FN は少し増えた（+0.021%）
- ズームどうしの IoU の差は +0.00017 ± 0.00008
- 種1は同じ種の4周目より IoU −0.00030 ± 0.00012。FN が +0.020% 増え、FP はほぼ同じ。どちらの種も multiclass より +0.0023 前後上で、合格条件（基準を下回らない）は満たす
- FN は周ごとに少しずつ増えている（multiclass 0.203% → 4周目 0.23% 前後 → 5周目 0.25% 前後）。生徒が人の縁を内側に削る方向で、次の周回しをするなら見張る

## 遅延（#92、`latency_e8zgg_s0.json`）

`litert.html#small/5/f16/mc_ft_e8zgg_s0`、5回の中央値。

| 経路 | p50 | p95 |
| --- | --- | --- |
| 1回（`LITERT_WEBGPU_COMPOSITE`、読み出し込み） | 5.4 ms | 5.6 ms |
| ズームを毎フレーム強制（`LITERT_WEBGPU_ZOOM_ALWAYS_COMPOSITE`、読み出し込み） | 6.4 ms | 6.6 ms |

前の候補（e8zg_s0、`../2026-11-30-ep-gt/`）のズームの経路と同じ 6.4 / 6.6 ms。同じ 181 テンソルのグラフで重みだけが違うので、予想どおり。

## 手の形の表（評価セット、#92、`shapes.txt`）

括弧の中は multiclass（1回の経路）との対の差と標準誤差。前の3列は `../2026-11-30-ep-gt/` と同じ値で、ハーネスが同じものを測っている。

| 一覧 | 指の数 | multiclass | multiclass ＋ ズーム | e8zg_s0 ＋ ズーム（前の候補） | e8zgg_s0（ズームなし） | **e8zgg_s0 ＋ ズーム** |
| --- | --- | --- | --- | --- | --- | --- |
| peace_300 | 1422 | 0.9093 | 0.9388 | 0.9789 | 0.9775 (+0.0682 ± 0.0094) | 0.9789 (+0.0696 ± 0.0096) |
| palm_300 | 1554 | 0.8172 | 0.8565 | 0.9627 | 0.9704 (+0.1532 ± 0.0146) | 0.9743 (+0.1570 ± 0.0147) |
| one_100 | 522 | 0.9425 | 0.9502 | 0.9808 | 0.9789 (+0.0364 ± 0.0127) | 0.9828 (+0.0402 ± 0.0132) |
| two_up_100 | 520 | 0.9558 | 0.9654 | 0.9962 | 0.9904 (+0.0346 ± 0.0115) | 0.9962 (+0.0404 ± 0.0144) |
| ok_100 | 489 | 0.9141 | 0.9407 | 0.9898 | 0.9857 (+0.0716 ± 0.0159) | 0.9939 (+0.0798 ± 0.0187) |
| rock_100 | 480 | 0.8875 | 0.9042 | 0.9792 | 0.9792 (+0.0917 ± 0.0185) | 0.9833 (+0.0958 ± 0.0197) |

- 前の候補に対して、palm_300 は +0.0116 ± 0.0038（19本増・1本減）。ほかの5つは同じ値か点推定で上（差は標準誤差の2倍に届かない）
- ズームなしの e8zgg_s0 だけでも、palm_300 は前の候補（ズームあり）より +0.0077 ± 0.0042。peace_300 は −0.0014 ± 0.0020
- multiclass に対して減った指は、e8zgg_s0 ＋ ズームで6つの一覧を合わせて3本（peace_300 で2本、one_100 で1本）。前の候補は1本

## 判断

種0（#90）では、指と EP の両方で今の候補を上回った。候補を替えるのは、種1で再現してからにした。

種1（#92）で、同じ種の4周目に対する指の伸びは再現した（peace +0.0082 ± 0.0030、palm +0.0104 ± 0.0036）。EP は種1で −0.00030 ± 0.00012 と少し下がったが、合格条件の基準（multiclass）からは +0.0023 上にある。遅延は変わらず、評価セットの手の形の表でも palm_300 で有意に上がった。

**候補の構成を e8zgg_s0 ＋ 2段のズームに替える。** 種0を選んだのは選択用のセット。報告用の評価セット（手の形の表）は選択に使っていない。周回しは、2026-12-01 の人間との決定どおりここで区切る（#47）。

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

# 種1（#92）
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e8zgg_s1 models/mc_ft_e8zgg_s1.tflite
# マスク: 上と同じ URL でモデルを mc_ft_e8zgg_s1 に。置き場は org の .cache/zsel/{peace,palm}_mc_ft_e8zgg_s1[_zoom]、ep_head1500_e8zgg_s1[_zoom]
# 遅延（単独で流す）
python3 -I bench/browser/serve_latency.py bench/results/2026-11-30-round5/latency_e8zgg_s0.json --port 8830
agent/chrome-headless --dump-dom 'http://127.0.0.1:8830/bench/browser/litert.html#small/5/f16/mc_ft_e8zgg_s0'
# 手の形の表: litert_masks.html#hagrid/<一覧>/crop43/{gpu,zoom}/mc_ft_e8zgg_s0 のマスクを出してから
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py shapes 'base=…/base/{list}' 'base_zoom=…/basezoom/{list}' 'e8zg_s0_zoom=…/e8zg_s0zoom/{list}' 'e8zgg_s0=…/e8zgg_s0/{list}' 'e8zgg_s0_zoom=…/e8zgg_s0zoom/{list}' --json shapes.json
```

マスクは org の `.cache/zsel/`、手の形の表のマスクは `.cache/zshape/`。教師の生成は誤り0、9,000枚中 6,332枚でズームがかかった（`hagrid_teacher_e8zg_run.json`）。
