# 計測用の canvas を CPU に置いていたため、大きいフレームで時間を多く数えていた（#138）

#136 で、`litert.html` の p95 がフレームの画素の数にほぼ比例して増えると分かった（生徒の1回の経路で 640×480 は 1.6 ms、1080p は 5.9 ms）。その内訳を分けた。

## 原因

`litert.html` はフレームを 2D canvas に描き、その canvas を計測の入力にする。この canvas は `willReadFrequently: true` で作っていて、Chrome はこの指定で canvas を CPU のメモリに置く。ページはこの canvas から画素を読まない（画素を読むのは 256×256 の `smallCtx` だけ）。

実際のカメラの映像は GPU 側にある。CPU の canvas は、計測にだけある負担になる。

## 確かめたこと

`litert.html#static,static1080/2/f16/<モデル>/<経路>/<cpucanvas か無指定>`。ハッシュの6番目の欄 `cpucanvas` で前の CPU の canvas に戻る。読み込みを CPU、GPU、CPU… と交互に、生徒は各3回、multiclass は各2回。1回の読み込みで各経路を2回、1回100フレーム。errors 0。生徒の6回は既定を変える前に測った（そのときは6番目の欄に `gpucanvas` を書いて GPU の canvas にした）。どちらの canvas だったかは各 JSON の `cpu_canvas` にあり、`summarize.py` がファイル名と合うかを確かめる。集計は `python3 summarize.py`（`summary.tsv`）。

| モデル | 入力 | 経路 | CPU の canvas の p95（合成なし、`segment_ms`） | GPU の canvas の p95（合成なし） |
| --- | --- | --- | --- | --- |
| 生徒 | 640×480 | 1回 | 1.6 ms | 0.9 ms |
| 生徒 | 1920×1080 | 1回 | 5.9 ms | 0.9 ms |
| 生徒 | 1920×1080 | ズーム毎回 | 6.8 ms | 1.5 ms |
| multiclass | 640×480 | 1回 | 3.2 ms | 2.7 ms |
| multiclass | 1920×1080 | 1回 | 7.1 ms | 2.8 ms |
| multiclass | 1920×1080 | ズーム毎回 | 9.5 ms | 5.25 ms |

どの組でも、CPU と GPU の範囲は重ならない（`summary.tsv`）。GPU の canvas では、1080p と 640×480 の時間が同じになる。

- アップロードを飛ばす経路 `LITERT_WEBGPU_GPUPRE_NOUPLOAD_COMPOSITE`（同じテクスチャで前処理、推論、読み出しだけ）でも、生徒の 1080p は CPU の canvas で 3.7 ms、GPU で 0.7 ms だった。この経路は canvas に触らない。Chrome は CPU の canvas への描画を遅らせて行うので、その描画が計測区間の `await` の間に動いていると見ている（推論）。CPU の canvas の時間は、アップロード（1080p で約 2.2 ms = 5.9 − 3.7）と、この描画の両方を含む
- GPU の canvas でも毎フレームの絵がモデルに届いている。動く `small` の入力で、ズームの箱（`ema_boxes` の raw）を2つの canvas で比べた。120フレームで座標の差の中央値は 0.002、最大 0.028。フレームからフレームへの箱の動きの中央値は 0.010 で、差より大きい（`small_ema_*.json`）
- マスクは MediaPipe と一致している。GPU の canvas で `mask_agreement_vs_mediapipe` の person IoU は生徒 0.9996、multiclass 0.9998

## 変えたこと

- `litert.html` の既定を GPU の canvas にした。前の数字と比べるときは `cpucanvas` を付ける
- 経路 `LITERT_WEBGPU_GPUPRE_NOUPLOAD_COMPOSITE` を足した

## 前の数字への影響

#138 より前の `litert.html` の時間は、すべて CPU の canvas で測っている。生徒と multiclass の比も変わる。640×480 の1回の経路で、前は 1.6 / 3.2 ms（0.50）、GPU の canvas では 0.9 / 2.7 ms（0.33）。前の結果のファイルは書き換えない。

WASM 1スレッドの物差し（#124）も動く。生徒の合成込み p95 は CPU の canvas で 5.2 ms、GPU の canvas で 4.0 ms（1回の測定、PR #139 の検証）。

`litert_masks.html` も CPU の canvas を使うが、時間は測らずマスクを書き出すだけなので変えていない。MediaPipe の `ImageSegmenter` の計測ページ `latency.html` は、もとから `willReadFrequently` なしの canvas を使っている。#45 で MediaPipe と LiteRT.js を比べたときは、LiteRT.js の側だけが CPU の canvas の負担を数えていた（推論、`latency.html` は2つの canvas で測り比べていない）。
