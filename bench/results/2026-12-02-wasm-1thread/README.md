# LiteRT.js の WASM 1スレッドで、multiclass と selfie の生徒を測る（#124）

#69 で決めた、モバイルの代わりの物差し。この Mac（M5 Max）の Chrome で、LiteRT.js の WASM（CPU）を1スレッドで動かし、1フレームの合成込みの p95 を multiclass に対する比で出す。合格の判定は実機で行い、この数字は候補を絞るのにだけ使う。

経路は `litert.html` の `LITERT_WASM_COMPOSITE`（前処理 → WASM で推論 → 背景の確率 → WebGL の合成と1画素の readPixels）。入力は static、1回の読み込みでウォームアップ20フレームのあと100フレーム。3つのモデルを交互に5巡読み込んだ（`r<巡>_<モデル>.json`）。集計は `python3 summarize.py`（`summary.tsv`）。

| モデル | p50（5回の中央値） | p95（5回の中央値、範囲） | p95 の multiclass に対する比 |
| --- | --- | --- | --- |
| selfie_multiclass_256x256 | 116.1 ms | 117.1 ms（117.0〜117.4） | 1.000 |
| selfie_segmenter | 5.0 ms | 5.2 ms（5.2〜5.3） | **0.044** |
| sg_ft_e8_cos1e3_hard_s0（今の生徒） | 5.0 ms | 5.2 ms（5.2〜5.3） | **0.044** |

- 15回ともエラーなし。`wasm_threads`（コンパイルの設定）と `wasm_runtime_threads`（読み込んだ wasm の実際のスレッド数）はどちらも 1。読み込まれたのは非スレッド版の `litert_wasm_internal.js`
- WASM の経路のマスクは MediaPipe（GPU）と person IoU 0.9989 以上で一致する。推論は確かに行われている
- 生徒は selfie_segmenter と同じ構造で重みだけが違うので、速さが同じなのは期待どおり
- multiclass が約23倍遅いのは、モデルの重さの差と見ている（tflite は 16.4 MB 対 250 KB）。プロファイルはとっていないので推論。合成と読み出しは `segment_ms` との差で selfie の2つが 1.5 ms、multiclass が 1.7 ms（p50）
- 別の実行系との突き合わせ: MediaPipe tasks-vision の CPU（WASM、1スレッド、#4）では multiclass 131 ms、selfie_segmenter 10.4 ms（比 0.079）。向きと桁は同じ。LiteRT.js の方が selfie で約2倍速い（理由は調べていない）
