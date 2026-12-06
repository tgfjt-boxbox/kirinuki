# ブラウザの手の拡大で、正方形の中は1回目との max を採る（#196）

#194（PR #195）で、Python の `6fm`（手の正方形の中で、2回目を貼る代わりに1回目との max を採る）が目標1の版 `6f` を上回った。同じことを `litert.js` の合成シェーダーと `litert_gpu.js` の `handZoomedAt` に入れた。値は背景の確率なので、人物の max は背景の min になる。羽の混ぜの前に min を採る。

## 結果

| 指標 | ブラウザの 6f（前） | ブラウザの 6fm | 差（± は SE） |
| --- | --- | --- | --- |
| peace_300 の指の生存率 | 0.9655 | 0.9712 | +0.0056 ± 0.0024（得た指 8、失った指 0） |
| palm_300 の指の生存率 | 0.9060 | 0.9202 | +0.0142 ± 0.0033（22 / 0） |
| EasyPortrait 4,000枚の IoU | 0.98061 | 0.98058 | base との差 −0.00002 ± 0.00004（条件 0.9803） |
| 人の正解 33枚の iou | 0.9117 | 0.9063 | |
| 合成込み p95（DETECT3、static / moving） | 13.4 / 13.4 ms | 13.4 / 13.4 ms | |

- 表の元は `fingers.txt`、`ep.txt`、`hand_gt.txt`、`latency_main.txt`、`latency_6fm.txt`
- 速さは同じ回に main の worktree と枝を続けて測った（5回、1回目を外した4回の中央値）。測り方は `2026-12-04-hand-zoom-browser/README.md` と同じ。min は1画素に1回の比較なので、p95 を決める手の推定（p50 6.0 ms に対し p95 13.4 ms）に比べて小さい
- 書き出しは `2026-12-04-browser-hand-masks/README.md` の手順で、置き場を `ORG/.cache/z196/hand/` にしたもの。採点は `score.sh ORG OUT`

## 限り

- 人の正解の iou は 6f より 0.005 低い。Python の `6fm` と同じ向き（#194）。max は手の外側にも画素を足す
- ちらつきは Python の IPN Hand でしか見ていない（`6fm` は base より増えない、`2026-12-06-skin-near-hands/ipn.md`）
