# デモをカメラ向けの動画用の重みで動かす（2026-12-14、#296）

デモ（`demo/`）は既定で `createKirinuki(out, { video: true })` を使う。`#default` を付けると既定の重み（静止画向け）になる。重みは `npm/kirinuki-video.tflite`（SHA-256 の先頭 `27248105`）と `npm/kirinuki.tflite`（`5eb5ecd5`）。

| 偽のカメラ（640×480、同じ画像を流す）、Apple M5 Max、Chrome 159 headless | 経路 | 60 フレームの中央値 | 背景に置き換わった画素 |
| --- | --- | --- | --- |
| `#selftest`（動画用の重み） | GPU | 1.9 ms | 50.3% |
| `#selftest,default`（既定の重み） | GPU | 2.0 ms | 50.3% |
| `#selftest`、GPU を切った Chrome | CPU | 11.1 ms | 50.1% |

各1回。動画用の重みでも、デモは GPU と CPU の両方の経路で動き、背景を置き換える。正確さは `2026-12-14-npm-video` で測った。

## 測り方

```
.venv/bin/python bench/browser/png_to_y4m.py bench/materials/public/office-peace.png CLIP.y4m
scripts/build_site.sh SITE
python3 bench/browser/serve_latency.py OUT.json --port PORT --root SITE --mask-dir DIR &
agent/chrome-headless --use-fake-device-for-media-stream --use-fake-ui-for-media-stream --use-file-for-fake-video-capture=CLIP.y4m --dump-dom http://127.0.0.1:PORT/demo/index.html#selftest
```

`#selftest,default` で既定の重み（#304 から、既定が既定の重みになり、動画用は `#selftest,video`）、`--disable-gpu --disable-webgl --disable-webgpu` を足すと CPU の経路。生の結果は `demo_video.json`、`demo_default.json`、`demo_nogpu.json`。
