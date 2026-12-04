# ブラウザの経路で手の拡大推定のマスクを書き出して測る（#158）

結論: **ブラウザの経路（LiteRT.js の WebGPU、`litert.html` と同じ `gpuHandZoomSegmenter` と `handBoxes`）の手の拡大推定は、Python の `hand_zoom.py` の 6f を再現する。** 人の正解・指の芯とも、Python と誤差の範囲で並ぶ。

`litert_masks.html` に `hand` の経路を足した。HandLandmarker（GPU、IMAGE モード、手2つまで）で手の正方形を出し（K=6、フレームに収める。#165）、手ごとに2回目を回し、`litert.js` の合成シェーダーと同じ式（`litert_gpu.js` の `handZoomedAt`）でフレームの解像度のマスクに貼る。画像どうしは別の写真なので、VIDEO モードの追跡は使わない。

## 書き出し方

kirinuki で、リストごとにサーバーを立て、別のコマンドで Chrome を呼ぶ（`agent/chrome-headless` はほかのコマンドとつなげない）。

```
python3 -I bench/browser/serve_latency.py ORG/.cache/z158d/peace_300.json --port 8917 --timeout 900 --mask-dir ORG/.cache/z158d/hand/peace_300
agent/chrome-headless --dump-dom 'http://127.0.0.1:8917/bench/browser/litert_masks.html#hagrid/peace_300/crop43/hand'
```

palm_300 は同じ形。EasyPortrait は `--mask-dir ORG/.cache/z158d/hand/ep` と `#ep/ids_all/whole/hand`（4,000枚で約14分）。採点は `score.sh ORG OUT [ep]`。

## 結果

base との差（± は SE）。base は Python の1回の推定、py6f は `bench/results/2026-12-04-fit-square` の Python の 6f。

| 物差し | py6f | ブラウザ | ブラウザ − py6f |
| --- | --- | --- | --- |
| 人の正解 33枚の iou | +0.0295 ± 0.0128 | +0.0336 ± 0.0130 | |
| peace_300 の指の芯 | +0.0556 ± 0.0097 | +0.0563 ± 0.0089 | +0.0007 ± 0.0037 |
| palm_300 の指の芯 | +0.0856 ± 0.0114 | +0.0888 ± 0.0122 | +0.0032 ± 0.0041 |

EasyPortrait 4,000枚（`ep.txt`。base はブラウザの1回の経路の `zep4k/base`）:

| 構成 | 誤検出 FP | 取りこぼし FN | 画像平均 IoU | base との差 |
| --- | --- | --- | --- | --- |
| base（ブラウザの1回） | 0.742% | 0.180% | 0.98060 | |
| py6f（Python） | 0.669% | 0.260% | 0.98030 | −0.00030 ± 0.00011 |
| ブラウザの手の拡大 | 0.745% | 0.177% | 0.98061 | +0.00001 ± 0.00004 |

ブラウザの手の拡大は、同じ経路の1回の推定と差がない。目標1の条件（EasyPortrait の人物 IoU が 98.03% を下回らない）を満たす。py6f の −0.0003 は Python とブラウザの経路の違いで、1回だけの Python（k0）でも同じだけ出る（`bench/results/2026-12-04-skin-boxes/ep.txt`）。

手が見つかった画像はブラウザで 64枚、Python の K=6 でマスクが変わった画像は 62枚で、重なりは 54枚（`ep_run.json` の `boxes` と `bench/results/2026-12-03-hand-zoom/ep_hand_ids.txt`）。HandLandmarker の Web 版と Python 版で、検出がわずかに違う。

## まだ見ていないこと

- ちらつき（#1 の動画が届いてから）
- 速さは `bench/results/2026-12-04-fit-square` で測った。この PR は `litert.js` を変えていない
