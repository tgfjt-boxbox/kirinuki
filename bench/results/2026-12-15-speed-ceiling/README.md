# 1 MiB の中で p95 15 ms に入る一番大きいモデル（2026-12-15、#318 の線3）

**結論: 容量の上限 1 MiB の中では、速さはもう制約ではない。** 合格条件（WebGL の合成まで含めた p95、PLAN.md）では、試した中で一番大きい 1 MiB 級の構成（`selfie_segmenter` の幅 2.25 倍・入力 384、約 1.01 MB／multiclass をチャンネル 0.32 に間引いた 1.00 MB）が、MediaPipe の GPU delegate で p95 7.6 ms・7.3 ms、LiteRT.js の WebGPU で 2.05 ms・2.00 ms。どちらも 15 ms の半分以下だった。**15 ms が効いてくるのは、マスクを `getAsFloat32Array` で CPU に読み戻す道だけ**で、そこでは入力 384 なら幅 1.25 倍（約 0.36 MB）までしか入らない。

## 測り方

- 640×480 の `moving` 入力（`bench/materials/public/office-peace.png` をフレームごとに左右 ±40 px・上下 ±20 px 動かす）、ウォームアップ 20 フレームのあと 100 フレーム。Apple M5 Max、Chrome 159 headless、`apple metal-3`
- 速さだけが知りたいので、**重みは学習していなくてよい**。幅を変えた版は `train/tflite_widen.py`（#288）の Net2Net なので元と同じ関数を計算し、どの入力でも person の面積比が 0.492〜0.495 で一致する。間引いた multiclass は学習していないので面積比は意味を持たない（0.96 前後）
- MediaPipe: `bench/browser/latency.html#MODELS/GPU,GPU_COMPOSITE/moving/REPEAT`。`GPU` はマスクを `getAsFloat32Array` で CPU に読み戻すまで、`GPU_COMPOSITE` はマスクをテクスチャのまま受け取り WebGL2 で背景と合成して 1 画素 `readPixels` するまで（合格条件はこちら）
- LiteRT.js: `bench/browser/speed_ceiling.html#MODELS/moving/REPEAT`（この Issue で足した）。npm のパッケージと同じ道（フレームを GPU に上げ、GPU で縮小・推論・背景確率、マスクだけ読み戻し、WebGL2 で合成）
- **モデルの並びに `hyb8` を交互に挟んだ。** GPU が混んでいればベースラインの側にも出る。学習は 51 分前に止まっており、`runs/.lock-gpu` は空いていた
- 回数は表の `runs` 列（`hyb8` は全部の回を合わせた数）。値は回ごとの p50・p95 の平均

## 表

容量は `models/` のファイルの大きさ。幅を変えた版だけは、`tflite_widen.py` が新しい重みを後ろに足して古い重みをファイルに残すため、**書き直したときの大きさ（live）を併記する**（差は一律 212,802 バイト）。1 MiB = 1,048,576 バイト。

| 構成 | 入力 | 容量（live） | MediaPipe GPU、読み戻しまで p95 | MediaPipe GPU、合成まで p95 | LiteRT.js WebGPU、合成まで p95 |
| --- | --- | --- | --- | --- | --- |
| `selfie_segmenter`（基準） | 256 | 249,537 | 7.75 | 2.50 | 1.45 |
| hyb8 = `npm/kirinuki.tflite`（基準） | 384 | 249,537 | 13.89 | 5.45 | 2.10 |
| hyb8 の入力を 256 に | 256 | 249,537 | 9.75 | 3.50 | 1.55 |
| hyb8 の入力を 512 に | 512 | 249,537 | 16.30 | 7.95 | 2.60 |
| 幅 1.25 倍 | 384 | 571,471（358,669） | 14.00 | 6.95 | 2.40 |
| 幅 1.5 倍 | 384 | 701,295（488,493） | 15.34 | 7.32 | 2.00 |
| 幅 1.75 倍 | 384 | 852,543（639,741） | 16.30 | 7.70 | 2.05 |
| 幅 2.0 倍 | 384 | 1,026,079（813,277） | 17.92 | 5.56 | 2.05 |
| 幅 2.25 倍 | 384 | 1,220,751（1,007,949） | 19.10 | 7.64 | 2.05 |
| 幅 1.75 倍 | 256 | 852,543（639,741） | 13.45 | 4.90 | 1.45 |
| 幅 2.25 倍 | 256 | 1,220,751（1,007,949） | 14.10 | 5.96 | 1.50 |
| multiclass をチャンネル 0.20 に | 256 | 487,833 | 14.80 | 6.45 | 2.80 |
| multiclass をチャンネル 0.32 に（#316 の候補） | 256 | 1,003,609 | 17.64 | 7.32 | 2.00 |
| multiclass をチャンネル 0.45 に（上限超え） | 256 | 1,827,369 | 21.20 | 6.50 | 2.05 |
| `selfie_multiclass_256x256`（基準） | 256 | 16,371,837 | 24.70 | 9.85 | 3.30 |

hyb8 を 1 としたときの比（合成まで p95）: MediaPipe は 0.46〜1.81、LiteRT.js は 0.69〜1.57。読み戻しまでの p95 では MediaPipe が 0.56〜1.78。

## 読み取れること

1. **合格条件（合成まで）では、1 MiB の中のどの構成も余裕で入る。** 一番大きい 1.01 MB の構成で MediaPipe 7.6 ms、LiteRT.js 2.05 ms。生徒の形は、速さではなく 1 MiB の容量だけで決めてよい
2. **LiteRT.js の WebGPU では、この範囲の計算量が時間にほとんど出ない。** 1.45〜2.40 ms の幅に全部が収まり、幅 2.25 倍・384（チャンネルが 2.25 倍なので畳み込みの積和は約 5 倍）でも hyb8 と同じ 2.05 ms。測り方が鈍いのではない: 入力を 256→512 にすれば 1.55→2.60 ms に動き、16 MB の multiclass は 3.30 ms になる。この大きさのモデルでは、フレームの上げ下ろしと合成が時間を決めている
3. **MediaPipe の GPU delegate は、同じ形で 5〜7 倍遅い。** 合成まで p95 で hyb8 が 5.45 ms（LiteRT.js 2.10 ms）。しかも大きさに素直に比例する（読み戻しまで p95 が幅 1→2.25 で 13.9→19.1 ms）。#311 の差し替えの道を採るアプリは、LiteRT.js の道より狭い条件で動くことになる
4. **読み戻しの道だけが 15 ms に当たる。** 入力 384 では幅 1.25 倍（0.36 MB、14.00 ms）まで。幅 1.5 倍は 15.34 ms で外れる。入力 256 なら幅 2.25 倍（1.01 MB、14.10 ms）まで入る。間引いた multiclass は 0.20（0.49 MB、14.80 ms）まで。入力の大きさが、容量よりはるかに強く効く
5. **同じ容量なら、入力を小さくするほうが幅を広げるより速い。** 幅 2.25 倍・256（1.01 MB）は、幅 1.25 倍・384（0.36 MB）より容量が 2.8 倍大きいのに、読み戻しまで p95 は同じ（14.10 対 14.00 ms）

## 注意

- `GPU_COMPOSITE` の値は、セグメンターを作り直すたびに 2 つの値のどちらかに寄る揺れがある（`docs/baselines.md` の 2026-11-26 の節と同じ現象）。幅 2.0 倍・384 が 5.56 ms と、幅 1.75 倍の 7.70 ms より速く出ているのはこれ。`runs` を 5 回まで増やしても残った。順位づけには読み戻しまでの p95 のほうが素直
- 間引いた multiclass は学習していない。学習後に同じ形なら同じ速さになるが、精度は #316・#317 の話
- 幅を変えた版の `.tflite` は `models/`（git の対象外）に作った。作り方は下の再現の節

## 再現

```
cp npm/kirinuki.tflite models/hyb8.tflite
.venv/bin/python -I train/tflite_resize.py models/hyb8.tflite models/hyb8_256.tflite 256
.venv/bin/python -I train/tflite_resize.py models/hyb8.tflite models/hyb8_512.tflite 512
# 幅（issue-288-wider-student の train/tflite_widen.py。256 で広げてから入力を戻す）
.venv/bin/python -I train/tflite_widen.py models/hyb8_256.tflite models/w225_256.tflite 2.25
.venv/bin/python -I train/tflite_resize.py models/w225_256.tflite models/w225_384.tflite 384
# 間引いた multiclass（issue-316-pruned-multiclass の train/prune.py と tflite_export.rebuild。学習なし）
#   MulticlassPerson(0.32) を作り、rebuild(net, TFLITE["multiclass"]) を models/mcp32_256.tflite に書く
# 計測（サーバーを立ててから chrome-headless を単独で呼ぶ）
.venv/bin/python -I bench/browser/serve_latency.py OUT.json --port 8771 --timeout 1800 &
agent/chrome-headless --dump-dom 'http://127.0.0.1:8771/bench/browser/latency.html#hyb8,w225_384/GPU,GPU_COMPOSITE/moving/3'
agent/chrome-headless --dump-dom 'http://127.0.0.1:8771/bench/browser/speed_ceiling.html#hyb8,w225_384/moving/2'
```

結果の JSON: `mp_size.json`（入力の大きさと基準）、`mp_width.json`（幅・384）、`mp_prune.json`（間引きと幅・256）、`mp_confirm.json`（境目の構成を 3 回ずつ）、`lrt_a.json`・`lrt_b.json`（LiteRT.js）。
