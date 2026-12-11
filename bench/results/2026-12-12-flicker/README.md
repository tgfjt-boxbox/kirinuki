# 人が動かない所でのちらつき（#259）

実務は映像（640×480、24fps）なので、1枚ごとの精度だけでなく、輪郭がフレームごとに揺れないかも、モデルを選ぶ理由になる。
連続するフレームで、正解が変わらないのにマスクが変わった画素を数える物差し `bench/eval_flicker.py` を足し、ブラウザの GPU delegate のマスクで3つのモデルを測った。

## 結果

グリーンバックの評価用の2本（学習に使っていない）の、先頭から連続する 300 フレームずつ。マスクは `bench/browser/greenscreen_masks.html` の GPU delegate（MediaPipe が 640×480 に引き伸ばしたもの）。Apple M5 Max、Chrome 159 headless。

| | selfie_segmenter | selfie_multiclass_256x256 | kirinuki（`npm/kirinuki.tflite`） |
| --- | --- | --- | --- |
| 偽のちらつき（‰、小さいほど良い） | 3.36 | 4.32 | **2.66** |
| 同: 手を多く動かす1本（30sec-hands） | 4.49 | 6.63 | **3.62** |
| 同: 手を近づけ離す1本（hands-near-far） | 2.22 | 2.00 | **1.71** |
| マスクが変わった画素（‰、参考） | 14.20 | 15.27 | 15.04 |
| 人物 IoU（600 フレームの平均） | 0.9791 | 0.9835 | **0.9869** |

- kirinuki は selfie_segmenter より **−0.70‰（−21%）**。フレームの組を 30 組ずつの塊に分けた標準誤差は 0.12 で、20 の塊のうち 95% で少ない。multiclass より −1.66‰（標準誤差 0.43）
- マスクが変わった画素の総数は3つでほぼ同じ（正解そのものが 2本の平均で約 16.6‰ 変わる）。kirinuki は、人が動いた所では同じだけ動き、動いていない所では揺れが少ない
- PyTorch で同じ重みを測った値（#258、2.61‰）と、ブラウザの値（2.66‰）は近い

## 物差しの定義

- **偽のちらつき**: 隣り合う2フレームで、0.5 で切ったマスクが変わり、正解のアルファ（0.5 で切ったもの）は変わらなかった画素の割合（千分率）。全部のフレームの組で平均し、2本の動画の平均を取る。両方のフレームで正しいモデルは 0 になるので、「動く誤り」を数える
- 輪郭のすぐそば（正解の輪郭から2画素以内）の揺れも数える。この中には、正解を2値にしたときに見えない1画素未満の本当の動きに、マスクが応じた分も入る（#258 で、偽のちらつきの約6割が輪郭から2画素以内）。そのため 0 にはならない
- 比べるときは、同じフレームの組どうしの差を取り、隣り合う組が似ているので 30 組の塊で標準誤差を出す

## 限り

- 動画はグリーンバックで撮った非公開の2本（人が写るので映像は公開しない）。外の人が再現できるように、比較表の列にするには、商用で使えるライセンスの公開の動画が要る（#259 の残り）
- 1台、1つのブラウザ。GPU delegate のマスクは同じ入力に対して決まった値になるので、回数は1回

## 再現

```
.venv/bin/python bench/eval_flicker.py set GREENSCREEN_GT_DIR data/flick300 --videos 30sec-hands,hands-near-far --frames 300
python3 bench/browser/serve_latency.py OUT/NAME.json --mask-dir OUT/NAME --port 8765 &
agent/chrome-headless --dump-dom 'http://localhost:8765/bench/browser/greenscreen_masks.html#flick300/NAME/GPU'
.venv/bin/python bench/eval_flicker.py score data/flick300 flicker.json --masks selfie_segmenter=OUT/selfie_segmenter \
  --masks selfie_multiclass_256x256=OUT/selfie_multiclass_256x256 --masks kirinuki=OUT/hyb3bw4_384_s3 --ref selfie_segmenter
```

`GREENSCREEN_GT_DIR` は `bench/results/2026-12-08-greenscreen/run.sh` が書く、全フレームの正解。`NAME` はモデルの名前で、ページは `models/NAME.tflite` を読む。kirinuki は `NAME=hyb3bw4_384_s3`（`npm/kirinuki.tflite` と同じファイル）で取った。`models/kirinuki.tflite` は古い別の重みなので使わない。
