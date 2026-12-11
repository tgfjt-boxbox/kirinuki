# ブラウザの比較表: Chrome の列

ブラウザで人物を切り抜くモデルを選ぶ人のための表の、最初の1列（#242、#204）。同じページ（`bench/browser/latency.html`）で、4つのモデルを GPU delegate と CPU（WASM）の両方で測った。精度の列は、すでに測った数字から引いた。

## 結果

Apple M5 Max、Chrome 159 headless（WebGPU のアダプタは apple metal-3）、MediaPipe tasks-vision の `ImageSegmenter`。640×480 の動く入力。値は5回の中央値で、括弧の中は5回の幅。

| | selfie_segmenter | selfie_segmenter_landscape | selfie_multiclass_256x256 | kirinuki（`npm/kirinuki.tflite`） |
| --- | --- | --- | --- | --- |
| 容量 | 249,537 B | 250,177 B | 16.4 MB | 249,537 B |
| 入力 | 256×256 | 144×256 | 256×256 | 384×384 |
| GPU、合成まで GPU のまま p50 / p95（ms） | 3.3 / 3.9 | 2.7 / 3.1 | 9.2 / 9.5 | 4.2 / 7.3（p95 の幅 3.3〜10.1） |
| GPU、マスクを CPU に読み戻す p50 / p95（ms） | 5.0 / 7.4 | 5.4 / 8.2 | 23.9 / 26.7 | 11.3 / 15.5 |
| CPU（WASM）p50 / p95（ms） | 13.7 / 14.2 | 11.7 / 12.5 | 155.4 / 157.5 | 18.5 / 19.2 |
| 指の残る割合（HaGRID v1 peace_300） | 0.660 | 0.711 | 0.909 | **0.948** |
| 人物 IoU（EasyPortrait test 4,000 枚） | 0.9705 | 0.9663 | **0.9803** | 0.9764 |

全 60 回の計測（4つのモデル × 3つの経路 × 5回、1回 100 フレーム）で、マスクが返らなかったフレームは 0。モデルと経路ごとの全部の行は `python3 bench/browser_table.py bench/results/2026-12-10-browser-table/chrome_*.json` で出る。

## 読み方

- **GPU がなくても、kirinuki は 24fps の予算（1フレーム約 41.7 ms）に収まる。** CPU で p95 19.2 ms。multiclass は CPU で 155 ms かかり、6fps 程度になる。GPU delegate が使えないブラウザや機械で、この差が効く
  - 追記（#247）: この CPU の列は WebGL のある Chrome で測った。MediaPipe の ImageSegmenter は CPU delegate でも WebGL が要り、WebGL のない環境では作れない。WebGL のない環境の数字は `2026-12-11-cpu-fallback`（LiteRT.js の WASM で p95 9.6 ms）
- 合成まで GPU のままの経路（実務の構成と同じ）では、4つとも p95 15 ms の条件を満たす。kirinuki は5回の最大でも 10.1 ms
- 読み戻す経路の kirinuki は p95 15.5 ms で、条件を少し超える。マスクを JavaScript の配列で受け取る使い方では、条件の外になりうる。`2026-12-10-hand-paste` では同じ経路で 13.8 ms だった。この回はほかの作業で load average が 7 前後あった（計測の前後に `uptime` で見た値）

## 測り方

- `bench/browser/latency.html#MODELS/MODES/moving/1` を `agent/chrome-headless` で開いた。`MODELS` と `MODES` はカンマ区切りで、1回のページの実行で全部の組を順に測る。5回のうち2回はモデルの順を逆にした（前に測ったモデルの影響を均すため）
- 時間は `segmentForVideo` を呼んでから、マスクを使い終わるまで（結果の JSON の `with_readback_ms`）。経路ごとの「使い終わる」は次のとおり
  - GPU、合成まで GPU のまま（`GPU_COMPOSITE`）: マスクのテクスチャで背景と合成し、1画素を読む。合成した画像とマスクの一致は5回とも 0.9999 以上（`composite_mask_agreement`）
  - GPU、読み戻す（`GPU`）: `getAsFloat32Array` でマスクを配列にする
  - CPU: 同上
- 呼び出しだけの時間（`call_ms`）は GPU で p50 0.3〜0.7 ms。GPU の経路の時間のほとんどは、推定の完了とマスクの受け渡しを待つ時間（推論。プロファイルは取っていない）
- kirinuki の行の重みは `models/hq384_s0.tflite`（`npm/kirinuki.tflite` と SHA-1 が一致）
- 精度の列は `2026-12-10-hand-paste`（kirinuki、selfie_segmenter、multiclass）と `docs/baselines.md`（landscape の指と EasyPortrait。元は `2026-11-26-easyportrait-full/baseline_iou_ep4000.json` で、selfie_segmenter と multiclass の値もこの計測と同じ）から引いた
- 生の結果: `chrome_r1..5.json`（GPU と CPU）、`chrome_composite_r1..5.json`（合成まで GPU のまま）

## 列の足し方

Safari と Firefox の列はまだない。この環境で自動で動かせるブラウザは `agent/chrome-headless` だけ。ほかのブラウザでは、`bench/browser/serve_latency.py OUT.json` を立てて同じ URL を開けば、同じ形の JSON が書かれる。`browser_table.py` は userAgent から環境を読むので、JSON を並べて渡せば行が増える。
