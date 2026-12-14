# MediaPipe の ImageSegmenter で、selfie_segmenter を kirinuki.tflite に差し替える（#310）

**結論: `@mediapipe/tasks-vision` 0.10.22-rc の `ImageSegmenter` を VIDEO モードで使っているアプリは、`modelAssetPath` を `kirinuki.tflite` に替えるだけで動く。手がとても近い 2 本の動画で、指は 94.8% → 99.7% 残り、人物 IoU は 0.963 → 0.979。代わりに `segmentForVideo` の p95 が 10.0 → 15.0 ms になる。**

重み: npm の `kirinuki.tflite`（SHA-256 の先頭 `5eb5ecd5`）。比べた相手は `models/selfie_segmenter.tflite`（MediaPipe の配布物、249,537 バイト）。

## 結果

`bench/browser/mediapipe_dropin.html` で、手がとても近い動画 2 本（gt1080 と同じ 30sec-hands と hands-near-far）の全 1,623 フレームを順に `segmentForVideo` に渡した。delegate は GPU、Apple M5 Max、Chrome 159 headless。正解のある 163 フレームを `bench/eval_greenscreen.py` で採点した（マスクは 640×480 で書き出し、1440×1080 に引き伸ばす）。

| | 人物 IoU | 指が残る割合（929 本） | 1080p の輪郭の誤差 | 両手が体の前を横切る場面（11） | `segmentForVideo` の p50 / p95 |
| --- | --- | --- | --- | --- | --- |
| selfie_segmenter | 0.9633 | 0.9483 | 0.2132 | 0.7782 | 8.9 / 10.0 ms |
| kirinuki.tflite | **0.9786** | **0.9968** | **0.1690** | **0.9079** | 10.1 / 15.0 ms（2 回とも同じ） |

- 正確さは、npm のパッケージの WebGPU の経路（2026-12-14-npm-webgpu、人物 IoU 0.9789）とほぼ同じ
- 時間は `segmentForVideo` の呼び出しと、confidence mask を `getAsFloat32Array()` で読み出すまで。最初の 20 回を除く 1,603 回。kirinuki は 2 回流して p50 と p95 が 0.1 ms 以内で同じ
- p95 の 15.0 ms は、24 fps の 1 フレーム 41.7 ms の約 1/3。このプロジェクトの速さの目安（1 フレームの p95 が 15 ms 以内）のちょうど境目
- confidence mask は 1 枚で、人の確率。selfie_segmenter と同じ読み方でよい

## 出し直し方

```sh
python3 bench/browser/serve_latency.py OUT.json --port PORT --timeout 900 --mask-dir MASKS &
agent/chrome-headless --dump-dom 'http://127.0.0.1:PORT/bench/browser/mediapipe_dropin.html#gsall/GPU/kirinuki'
```

`#gsall/GPU/selfie_segmenter` で比べる相手。`data/gsall` は 2026-12-14-npm-video と同じ。生の結果は `mp_gt.json`、`mp_gt2.json`（kirinuki）、`mp_gt_selfie.json`。
