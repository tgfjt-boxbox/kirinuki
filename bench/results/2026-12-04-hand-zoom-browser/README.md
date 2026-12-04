# 手のまわりの拡大推定をブラウザで動かした速さ（#160、#158）

`bench/hand_zoom.py` の K=6（HandLandmarker の手の箱を6倍した正方形で multiclass をもう1回回し、縁 8px をぼかして貼る）を、`litert_gpu.js` の `gpuHandZoomSegmenter` と `litert.html` の合成シェーダーに入れた。手は2つまで。

結論: **HandLandmarker を同じフレームの中で呼ぶ限り、合成込み p95 8 ms に収まらない。** 手の推定1回で約 8 ms かかり、3フレームおきにしても、推定するフレームが p95 を決める。2回目の推定そのもの（手1つ）は約 2 ms で、手の推定がなければ合成込み p50 は約 6 ms になる。

## 測り方

```
python3 -I bench/browser/serve_latency.py OUT.json --port 8904 --timeout 1500
agent/chrome-headless --dump-dom 'http://127.0.0.1:8904/bench/browser/litert.html#static,nohand,moving/5/f16/selfie_multiclass_256x256/LITERT_WEBGPU_GPUPRE_COMPOSITE,LITERT_WEBGPU_HANDS_ONLY_COMPOSITE,LITERT_WEBGPU_HAND_ZOOM_COMPOSITE,LITERT_WEBGPU_HAND_ZOOM_DETECT3_COMPOSITE,LITERT_WEBGPU_HAND_ZOOM_DETECT3_ZOOM2_COMPOSITE'
python3 -I bench/results/2026-12-04-hand-zoom-browser/summarize.py OUT.json
```

1回の読み込みで、経路を5回ずつ交互に回した（1回 100フレーム、前に 20フレームの空回し）。1回目は外し、残り4回の中央値を出した（#136）。Apple M5 Max、Chrome 159（headless）。生の結果は `latency.json`、表は `latency.txt`。

- `GPUPRE`: 今の1回の経路（基準）
- `HANDS_ONLY`: 1回の経路の前に HandLandmarker（GPU、VIDEO モード、手2つまで）を呼ぶだけ。結果は使わない
- `HAND_ZOOM`: 毎フレーム手を推定し、手ごとに2回目
- `HAND_ZOOM_DETECT3`: 手の推定を3フレームおき。間のフレームは前の箱で2回目を回す
- `HAND_ZOOM_DETECT3_ZOOM2`: さらに2回目を1フレームおき。間のフレームは前の手のマスクを前の箱のまま貼る
- 入力 `nohand` は `static` と同じ素材を 1.2倍にして左へずらし、上げた手をフレームの外に出したもの

## 結果（合成込み、ms）

| 入力 | 経路 | p50 | p95 | 手の箱 / フレーム |
| --- | --- | --- | --- | --- |
| static | GPUPRE | 3.1 | 3.3 | 0 |
| static | HANDS_ONLY | 11.1 | 12.4 | 0 |
| static | HAND_ZOOM | 15.2 | 15.9 | 1.00 |
| static | HAND_ZOOM_DETECT3 | 6.0 | 13.4 | 1.00 |
| static | HAND_ZOOM_DETECT3_ZOOM2 | 5.8 | 13.2 | 1.00 |
| nohand | GPUPRE | 3.2 | 3.4 | 0 |
| nohand | HAND_ZOOM | 11.5 | 11.9 | 0 |
| nohand | HAND_ZOOM_DETECT3 | 3.9 | 12.1 | 0 |
| moving | HAND_ZOOM | 14.3 | 18.3 | 0.82 |
| moving | HAND_ZOOM_DETECT3 | 6.2 | 13.8 | 0.82 |

全行は `latency.txt`。4回の p95 の幅は多くの行で 0.5 ms 以内。`HAND_ZOOM` の static と nohand で1回ずつ 25〜29 ms の外れがあった。

## 手の推定の 8 ms は何か

- 手のない `nohand` でも `static` でも、推定1回の増分は約 8 ms で変わらない。VIDEO モードは手を追えている間は手のひらの検出を飛ばすので、モデルの計算が律速なら `static` の方が軽いはず（推測）
- CPU（XNNPACK）で推定すると約 34 ms 増えた（`latency_cpu_landmarker.txt`、1回だけの計測）。GPU の方が速い
- 使い捨てのページで、WebGPU を一切使わずに推定だけを 100回続けて測ると、p50 が 8〜28 ms と設定ごとに揺れ、320×240 に縮めた入力の方が 640×480 より遅かった（28.4 ms と 14.6 ms）。入力の大きさに沿わないので、モデルの計算ではなく、MediaPipe の GPU 経路の同期か読み戻しが律速だと推測する。プロファイルは取っていない

どちらにしても、手の推定を同じフレームの中で待つ形は 8 ms に収まらない。次の手は、手の推定を使わずに箱を作ること（#161。multiclass の1回目の「体の肌」クラスの連結成分から箱を作ると、Python では指の芯の伸びの8〜9割が残った）。

## まだ見ていないこと

- `static` の素材は手が大きく左端にあるので、K=6 の正方形はフレームで切られてフレーム全体（`[0, 0, 1, 1]`）になる。この入力の `HAND_ZOOM` は全体をもう1回推定しているだけで、マスクは1回の経路と見た目が変わらない（PR #162 の検証）。速さの増分（1パス分）はそのまま使える。正方形の中だけを貼る動きは、検証で K=3 にして確かめた（正方形の外の差は 0、縁に継ぎ目なし）
- 合成シェーダーは縁からの距離を画素の中心で測るので、重みは `hand_zoom.py` より 0.5 画素ぶん大きい

- ブラウザのマスクの質（`hand_zoom.py` の数字と比べ直す）。合成シェーダーは `hand_zoom.py` と同じ重みの式で書いたが、画素の一致は確かめていない
- 箱の EMA。手の推定の箱は使っていない
