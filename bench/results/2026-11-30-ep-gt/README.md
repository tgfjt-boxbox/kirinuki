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

## 種1（#88）

| | e8zz_s1（3周目） | **e8zg_s1** | e8zg_s0 |
| --- | --- | --- | --- |
| select peace | 0.9720 | 0.9747 | 0.9795 |
| select palm | 0.9341 | 0.9348 | 0.9419 |
| EP の FP | 0.826% | 0.595% | 0.615% |
| EP IoU の multiclass との差 | −0.00048 ± 0.00037 | **+0.00270 ± 0.00039** | +0.00206 ± 0.00045 |

- EP は種1でも再現した。FP は multiclass より −0.160% ± 0.014%
- 指は同じ種の3周目に対して peace +0.0027 ± 0.0017（5本増・1本減）、palm +0.0007 ± 0.0024（7・6）。減らしはしないが、種0の伸びの大きさは種1では出ない（`select_*_300_s1.json`）

## 遅延（#88）

`litert.html#small/5/f16/<モデル>`、5回の中央値。毎フレーム強制でズームする経路（`LITERT_WEBGPU_ZOOM_ALWAYS_COMPOSITE`）の、読み出し込みの時間。

| | p50 | p95 |
| --- | --- | --- |
| e8z_s0（前の候補） | 6.4 ms | 6.6 ms |
| e8zg_s0 | 6.5 ms | 6.6 ms |

重みだけが違う同じグラフなので、差は 0.1 ms の丸めの範囲に収まる。`latency_*.json` の5回とも p95 は 6.5〜6.7 ms。

## 手の形の表（評価セット、#88）

括弧の中は multiclass（1回の経路）との対の差と標準誤差。前の3列は `../2026-11-30-shape-table/` と同じ値で、ハーネスが同じものを測っている。

| 一覧 | 指の数 | multiclass | multiclass ＋ ズーム | e8z_s0 ＋ ズーム（前の候補） | **e8zg_s0 ＋ ズーム** |
| --- | --- | --- | --- | --- | --- |
| peace_300 | 1422 | 0.9093 | 0.9388 | 0.9747 (+0.0654 ± 0.0092) | 0.9789 (+0.0696 ± 0.0093) |
| palm_300 | 1554 | 0.8172 | 0.8565 | 0.9402 (+0.1229 ± 0.0124) | 0.9627 (+0.1454 ± 0.0139) |
| one_100 | 522 | 0.9425 | 0.9502 | 0.9732 (+0.0307 ± 0.0105) | 0.9808 (+0.0383 ± 0.0131) |
| two_up_100 | 520 | 0.9558 | 0.9654 | 0.9923 (+0.0365 ± 0.0122) | 0.9962 (+0.0404 ± 0.0144) |
| ok_100 | 489 | 0.9141 | 0.9407 | 0.9816 (+0.0675 ± 0.0147) | 0.9898 (+0.0757 ± 0.0173) |
| rock_100 | 480 | 0.8875 | 0.9042 | 0.9729 (+0.0854 ± 0.0183) | 0.9792 (+0.0917 ± 0.0195) |

- 前の候補に対して、6つの一覧すべてで点推定が上がった。palm_300 は +0.0225 ± 0.0049（35本増・0本減）、peace_300 は +0.0042 ± 0.0022（7・1）。100枚の一覧は差が標準誤差の2倍に届かない
- multiclass に対して減った指は、6つの一覧を合わせて1本（one_100）

## 判断

種0では指と EP の両方で前の候補を上回り、EP は種1でも再現した。遅延は変わらない。候補の構成を e8zg_s0 ＋ 2段のズームに替える（#47 のコメント）。

## 再現

```
.venv/bin/python -I bench/results/2026-11-30-ep-gt/gt_masks.py   # teacher_e8z2gt を作る
agent/train-mps --init multiclass --epochs 8 --batch 16 --lr 1e-5 --flip --teacher teacher_e8z2gt --seed 0 --data hagrid:data/hagrid_v1/train_500.txt:9000 ep_train:data/easyportrait_train/ids_1000.txt --name mc_ft_e8zg_s0
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e8zg_s0 models/mc_ft_e8zg_s0.tflite
# マスク: litert_masks.html#hagrid/select_peace_300/crop43/gpu/mc_ft_e8zg_s0（zoom も）、#ep/ids_head1500/whole/gpu/mc_ft_e8zg_s0（zoom も）
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 e8z_s0zoom=… e8zz_s0=… e8zg_s0=… e8zg_s0zoom=… --json select_peace_300.json
.venv/bin/python -I bench/results/2026-11-30-ep-gt/ep_errors.py
# 遅延: serve_latency.py OUT.json と chrome-headless …/litert.html#small/5/f16/mc_ft_e8zg_s0（単独で流す）
# 手の形の表: 6つの一覧のマスクを litert_masks.html#hagrid/<一覧>/crop43/zoom/mc_ft_e8zg_s0 で出してから
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py shapes 'base=…/base/{list}' 'base_zoom=…/basezoom/{list}' 'e8z_s0_zoom=…/e8z_s0zoom/{list}' 'e8zg_s0_zoom=…/e8zg_s0zoom/{list}' --json shapes.json
```

1エポック約 146 秒、8エポックで約20分。マスクは org の `.cache/zsel/`、手の形の表のマスクは `.cache/zshape/`。Chrome は1つのプロファイルを使うので、`chrome-headless` は同時に1つしか動かない。
