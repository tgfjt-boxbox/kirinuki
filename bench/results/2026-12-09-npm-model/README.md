# npm のモデル `kirinuki.tflite` を、置き換える相手と並べて測る

`npm/README.md` の「選ぶ基準」の数字の出どころ。`kirinuki.tflite` は `sg384_nogs_s0`（`2026-12-09-bigger-input` の再現の手順から greenscreen のデータを除いたもの。PR #233）。

## 結果

| | selfie_segmenter | selfie_multiclass_256x256 | kirinuki.tflite |
| --- | --- | --- | --- |
| 容量 | 249,537 B | 16.4 MB | 249,537 B |
| 推定の速さ p50 / p95（ms） | 4.9 / 5.8 | 25.4 / 42.7 | 9.6 / 13.6 |
| 指の残る割合（HaGRID v1 peace_300、1,422 本） | 0.660 | 0.909 | **0.933** |
| 人物 IoU（EasyPortrait test 4,000 枚、画像平均） | 0.9705 | **0.9803** | 0.9760 |
| Boundary F（同） | 0.830 | **0.869** | 0.847 |
| 手がとても近い動画: 人物 IoU | 0.9633 | **0.9831** | 0.9395 |
| 同: 1080p の輪郭の誤差（小さいほど良い） | 0.2099 | **0.1898** | 0.2026 |
| 同: 指の残る割合 | 0.948 | **0.980** | 0.877 |

## 測り方

- **速さ**: `bench/browser/latency.html#MODEL/GPU/moving/5`（640×480 の動く入力、マスクを Float32Array に読み戻すまで、100 フレームを5回）。値は5回の p50 と p95 の中央値。Apple M5 Max、Chrome 159 headless。裏で CPU の重い評価が走っていた時間帯に、3つを続けて測った。絶対値は `2026-12-09-bigger-input` の表（256 で 7.5 ms、384 で 9.8 ms）と時間帯で変わるので、同じ表の中の比で読む
- **指**: `train/eval.sh RUN OUT ep`（学習したモデルは PyTorch の出力、基準の3つは Python の MediaPipe）。標準誤差は 0.010〜0.023
- **EasyPortrait**: 3つとも Python の MediaPipe（`bench/eval_person_iou.py` の `MODELS` に `kirinuki` を足して呼んだ）。Python の MediaPipe はマスクを右に約2画素ずらす（#224）が、3つに同じようにかかる。`kirinuki.tflite` の値（0.9760）は PyTorch の値（0.9762）と合い、tflite への書き出しに問題がないことも確かめた
- **手がとても近い動画**: グリーンバックで撮った評価用の2本（1440×1080、163 フレーム、正解はグリーンバックから作ったアルファ）。マスクはブラウザの GPU delegate（`2026-12-09-browser-gpu-edges` の手順）。映像は公開しない。基準の2つの値は `2026-12-09-browser-gpu-edges` の表から取った

## 読み方

- `kirinuki.tflite` は、指（peace_300 の手の5本の指すべてで数えた残る割合）で3つの中で一番良く、容量は selfie_segmenter と同じ、速さは multiclass の約 2.6 倍
- 人物全体の IoU と輪郭は、selfie_segmenter より良く multiclass より悪い
- **手がカメラにとても近い場面では、selfie_segmenter より悪い**。手が近い動画の2本のうち、近い方（30sec-hands）では人物 IoU 0.8925、指の残る割合 0.783。公開データ（HaGRID、EasyPortrait）には手がとても近い画像がほとんどなく、それだけで学ぶとこの場面が弱くなる（#217、2026-12-08 の報告で「前の生徒」が手の近い実写で元より悪かったのと同じ傾向）。グリーンバックの映像を足して学んだ版（`sg_gs384_s0`）はこの場面で人物 IoU 0.9917、輪郭の誤差 0.1114、指 1.000 と3つより良いが、公開していない（`2026-12-09-bigger-input/eval.md`）
- 種は 0 のひとつだけ
