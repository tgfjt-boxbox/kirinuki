# 目標1の候補 e8zgg_s0 のちらつき（#95）

#57 の指標（`bench/flicker.py`）で、目標1の候補 e8zgg_s0 を multiclass と並べた。HaGRID peace_300 の先頭 150 枚を 1.2 倍にし、640×480 の窓を1フレームに step 画素ずつ斜めに動かした 24 フレームの合成クリップ。値は、連続する2フレームの人物マスクの食い違い（|A xor B| / |A or B|）の平均。「最大」はクリップごとの最大の組の平均。矩形の EMA は 0.3（今の既定）。モデルは MediaPipe（CPU）で動かした。

`flicker.py` に `--model` を足し、multiclass と同じグラフの fine-tune を読めるようにした。

## 結果

| | step 1 平均 | step 1 最大 | step 4 平均 | step 4 最大 |
| --- | --- | --- | --- | --- |
| multiclass | 0.0186 | 0.0457 | 0.0330 | 0.0725 |
| multiclass ＋ ズーム | 0.0187 | 0.0443 | 0.0318 | 0.0741 |
| e8zgg_s0（ズームなし） | 0.0129 | 0.0264 | 0.0238 | 0.0509 |
| **e8zgg_s0 ＋ ズーム（候補）** | 0.0137 | 0.0296 | 0.0241 | 0.0515 |

対の差（150 クリップ、`paired.txt`）:

- 候補（e8zgg_s0 ＋ ズーム）は multiclass（1回）より、step 1 で −0.0049 ± 0.0016、step 4 で −0.0090 ± 0.0035
- ズームどうしでも、ズームなしどうしでも、e8zgg_s0 は平均・最大とも multiclass より少ない
- e8zgg_s0 にズームを足すと、step 1 で +0.00075 ± 0.00033 増える。multiclass にズームを足したときの差（+0.00006 ± 0.00086）より大きいが、e8zgg_s0 ＋ ズームは multiclass の1回より少ないままである
- 動かない入力（同じフレームを3回）の食い違いは、どれも 0.0001 未満（e8zgg_s0）と 0.0008 未満（multiclass）

multiclass の4つの値は `../2026-11-28-box-ema/s{1,4}_e0.3.json` と同じで、ハーネスが同じものを測っていることを確かめた。

## 再現

```
# kirinuki で、モデルごと・step ごとに（150 クリップで約4分。4本を並べて流した）
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/flicker.py OUT.json --model mc_ft_e8zgg_s0 --limit 150 --scale 1.2 --step 1 --box-ema 0.3
.venv/bin/python -I bench/results/2026-12-01-flicker-e8zgg/paired.py
```
