# GPU が使えないときの CPU の経路（#247）

npm のパッケージは、GPU が使えないブラウザでは動かなかった。推論は MediaPipe の GPU delegate、合成は WebGL2 だけだったため。
ハードウェアの WebGL2 がないときに、CPU で推論して 2D の canvas で合成する経路を足した。

## 結果

Apple M5 Max、Chrome headless、640×480 の静止画（`bench/materials/public/office-peace.png` の中央を切り出したもの）を 60 回 `draw`。
時間は最初の 10 回を除いた 50 回の p50 と p95。1回ずつの計測。

| 環境 | 選ばれた経路 | `draw` の p50 / p95（ms） | GPU の経路とのマスクの IoU | 合成の誤差（最大、256 段階） |
| --- | --- | --- | --- | --- |
| ふつうの Chrome、`backend` は自動 | gpu | 5.4 / 6.3 | 1（同じ ImageSegmenter と比べて差 0） | 0.5 |
| ふつうの Chrome、`backend: "cpu"` | cpu | 10.6 / 11.2 | 0.9998 | 0.5 |
| `--disable-gpu --disable-webgl --disable-webgpu`、自動 | cpu | 9.1 / 9.6 | 0.9991 | 0.5 |

- 合格の基準（#247）は、WebGL と GPU を切った Chrome でデモが動くこと、CPU の版のマスクが GPU の版と IoU 0.99 以上、p95 が 33 ms 以下。3つとも満たした
- デモ（`demo/index.html#selftest`、偽のカメラに同じ画像）も、GPU を切った Chrome で CPU の経路を選んで動いた（`demo_nogpu.json`。60 フレームの中央値 9.3 ms、背景に置き換わった画素 50%）

## 分かったこと

- **MediaPipe の ImageSegmenter は、CPU delegate でも WebGL が要る。** WebGL を切った Chrome では `kGpuService ... emscripten_webgl_create_context() returned error 0` で作れなかった（tasks-vision 0.10.22-rc.20250304）。`2026-12-10-browser-table` の CPU の列（p95 19.2 ms）は WebGL のある Chrome で測った数字で、GPU のない環境の数字ではなかった。そのため CPU の経路の推論は LiteRT.js（`@litertjs/core` 2.6.0、WASM）で行う
- GPU を切った Chrome の方が CPU の経路は速かった（p95 9.6 ms 対 11.2 ms）。2D の canvas がソフトウェアで描かれ、`getImageData` が GPU からの読み戻しを待たないためと推測している（プロファイルは取っていない）
- 2つの CPU の版で IoU が違う（0.9998 と 0.9991）のは、入力を 384×384 に縮める `drawImage` が、GPU のありなしで違う縮め方をするためと推測している（確かめていない）

## 経路の選び方

`createKirinuki` は、捨てる canvas で `getContext("webgl2", { failIfMajorPerformanceCaveat: true })` を試す。取れれば GPU、取れなければ CPU。
ソフトウェアの WebGL（SwiftShader など）も CPU の経路に回る。`options.backend` で固定できる。
CPU の経路は、`@litertjs/core` を動的 import で読むので、GPU の経路のページは LiteRT.js を取得しない。

## 測り方

```
scripts/build_npm.sh bench/browser/.npm-build
python3 bench/browser/serve_latency.py OUT.json --mask-dir DIR &
agent/chrome-headless --dump-dom 'http://127.0.0.1:8765/bench/browser/npm_selftest.html'        # 自動
agent/chrome-headless --dump-dom 'http://127.0.0.1:8765/bench/browser/npm_selftest.html#cpu'    # CPU に固定
agent/chrome-headless --disable-gpu --disable-webgl --disable-webgpu --dump-dom 'http://127.0.0.1:8765/bench/browser/npm_selftest.html'
```

- ページはマスクを `DIR/npm_<経路>_person_f32.png` に生の float32 で書く（拡張子は serve_latency の制限で png）。GPU を切った Chrome では比べる GPU の ImageSegmenter が作れないので、そのときの IoU は2つのファイルを比べて出した（0.5 で二値化）
- デモは `scripts/build_site.sh` の出力を `serve_latency.py --root` で配り、`--use-fake-device-for-media-stream --use-fake-ui-for-media-stream --use-file-for-fake-video-capture=CLIP.y4m` を足して `demo/index.html#selftest` を開いた。CLIP は `bench/browser/png_to_y4m.py` で同じ画像から作った
- 生の結果: `auto_gpu.json`、`cpu.json`、`auto_nogpu.json`、`demo_nogpu.json`
