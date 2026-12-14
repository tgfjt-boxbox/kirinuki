# 同梱の重み（`hyb8bw4_384_s0`）で、npm の README の数字を測り直す（2026-12-14）

`npm/README.md` の比較の数字は、#255 で同梱した `hyb3bw4_384_s3` で測ったものだった（`2026-12-11-box-weight`）。その後 #265 と #269 で `npm/kirinuki.tflite` を差し替えたが、数字は測り直していなかった（#277）。今の `npm/kirinuki.tflite` は `models/hyb8bw4_384_s0.tflite` と SHA-256 が同じ（`5eb5ecd5…`）。

## 結果

| | `hyb3bw4_384_s3`（前の数字） | `hyb8bw4_384_s0`（今の同梱） | README の表記 |
| --- | --- | --- | --- |
| 手がとても近い動画: 人物 IoU | 0.9794 | 0.9786 | 0.979 |
| 同: 失敗の場面の外 / 中（152 / 11 フレーム） | 0.9867 / 0.9064 | 0.9859 / 0.9077 | 中は 0.91 |
| 同: 1080p の輪郭の誤差（小さいほど良い） | **0.1569** | 0.1659 | 載せていない |
| 同: Boundary F | **0.9558** | 0.9502 | 載せていない |
| 同: 指の残る割合（929 本） | 0.9968 | 0.9978 | 載せていない |
| 指の残る割合（HaGRID v1 peace_300） | 0.954 | 0.9543 | 95% |
| 人物 IoU（EasyPortrait test 4,000 枚） | 0.9758 | 0.9759 | 0.976 |
| 推定の速さ p50 / p95（ms、5回の中央値） | 9.6 / 13.4 | 9.6 / 13.4 | 9.6 ms、13.4 ms |

- README の表と文の数字は、丸めるとすべて同じになる。直すのは、数字の出典のリンクだけ
- 1080p の輪郭の誤差は、hyb3 から +0.0090 悪い。2本の動画のどちらでも悪い（30sec-hands 0.1777 → 0.1898、hands-near-far 0.1317 → 0.1370）。#269 の差し替えの判定は、この値を見ていなかった。selfie_segmenter（0.2099）と multiclass（0.1898）よりはまだ小さい。種は1つずつなので、種の幅は分からない
- `gpu:hyb3` の行は、前の数字（0.9794、0.1569、0.9968）と同じ値を再現した。手順が前と同じであることの確かめ

## 測り方

- **手がとても近い動画**: グリーンバックで撮った評価用の2本（1440×1080、163 フレーム、公開しない）。マスクはブラウザの GPU delegate で作り（`bench/browser/greenscreen_masks.html`、Apple M5 Max、Chrome 159 headless）、`bench/eval_greenscreen.py data/gt1080 eval.json --models oracle_256 --masks gpu:hyb3=DIR --masks gpu:hyb8=DIR` で採点した（`eval.json`）。場面の中と外は `2026-12-10-hand-paste/scene.py`
- **peace_300 と EasyPortrait**: #269 の値（`2026-12-13-hyb8-seeds`）
- **速さ**: `bench/browser/latency.html#hyb8bw4_384_s0/GPU/moving/5`（640×480 の動く入力、100 フレームを5回）。生の結果は `latency_hyb8bw4_384_s0.json`。5回の p50 は 9.4〜9.7 ms、p95 は 12.5〜13.8 ms
