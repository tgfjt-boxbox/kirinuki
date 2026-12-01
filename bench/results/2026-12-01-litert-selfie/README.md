# LiteRT.js の経路で selfie_segmenter を動かす（#69、#102）

`litert_core.js` の `modelKind` が、グラフの出力のチャンネル数（6 か 1）から、入力の写し方（[−1, 1] か [0, 1]）と背景の確率の出し方（softmax の0番か、1 − 人物の確率）を選ぶ。fine-tune した tflite も、元のモデルと同じグラフなので同じ表で選ばれる。

## 正しさ

- **multiclass は変わらない。** select_palm_300 の GPU の経路のマスク 300枚が、変更前（org の `.cache/zsel/palm_selfie_multiclass_256x256`）と画素単位で同じ（`maskdiff.py`、最大差 0/255）
- **selfie の経路は MediaPipe と合う。** office-peace で、生徒の LiteRT.js のマスクと MediaPipe のマスクの person IoU は CPU の経路 0.9994、GPU の経路 0.9997（multiclass は 0.9993、0.9998）。`latency_*.json` の `mask_agreement_vs_mediapipe`
- 学習前の selfie_segmenter の、ブラウザの経路と PyTorch の経路（`train/predict.py`）の差: select_palm_300 で閾値をまたぐ画素 0.18%。multiclass どうしの同じ比較は 0.17%で、同じ程度

## 指（選択用のセット、ブラウザの GPU の経路、`fingers_select_*.txt`）

| | select_peace（1,462本） | select_palm（1,533本） |
| --- | --- | --- |
| multiclass | 0.9090 | 0.7997 |
| selfie_segmenter（学習前） | 0.6635 | 0.5780 |
| 生徒 lr 3e-4 種0 | 0.9172 | 0.8134 |
| 生徒 lr 3e-4 種1 | 0.8858 | 0.8004 |
| 生徒 lr 3e-4 種2 | 0.9343 | 0.8311 |

PyTorch の経路（#100）とほぼ同じ値になる（種0の peace は 0.9207 と 0.9172）。multiclass との差は、どの種も ±2 SE の中（peace −0.0233〜+0.0253、palm +0.0007〜+0.0313、SE 0.015〜0.019）。

## 遅延（office-peace、static、100フレームを5回、各回の値の中央値、`latency.txt`）

| 経路 | multiclass p95 | 生徒 p95 |
| --- | --- | --- |
| GPU の前処理、読み戻し込み（GPUPRE） | 4.1 ms | 2.4 ms |
| 2段のズームを毎フレーム強制、読み戻し込み（ZOOM_ALWAYS） | 6.9 ms | 3.4 ms |
| CPU の前処理、読み戻し込み（COMPOSITE） | 6.0 ms | 3.3 ms |

- 生徒は2段のズームを毎フレームかけても 3.4 ms で、multiclass の1回（4.1 ms）より速い
- multiclass の COMPOSITE の 6.0 ms は #28 の基準と同じ（悪化なし）
- 測ったのは Mac Studio（Apple M5 Max）。#69 のモバイルの基準環境での値ではない

## 再現

```
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/sg_ft_e8_lr3e4_s0 models/sg_ft_e8_lr3e4_s0.tflite
python3 -I bench/browser/serve_latency.py OUT.json --port 8810 --mask-dir MASKS &
agent/chrome-headless --dump-dom http://127.0.0.1:8810/bench/browser/litert_masks.html#hagrid/select_peace_300/crop43/gpu/sg_ft_e8_lr3e4_s0
PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 multiclass=../.cache/zsel/peace_selfie_multiclass_256x256 lr3e4_s0=MASKS
python3 -I bench/browser/serve_latency.py latency.json --port 8830 &
agent/chrome-headless --dump-dom http://127.0.0.1:8830/bench/browser/litert.html#static/5/f16/sg_ft_e8_lr3e4_s0
python3 -I bench/results/2026-12-01-litert-selfie/latency.py
```
