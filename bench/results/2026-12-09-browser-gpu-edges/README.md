# 1080p の輪郭の誤差を、ブラウザの GPU delegate のマスクで測り直す（#224）

`eval_greenscreen.py` は Python の MediaPipe（CPU）でマスクを作る。この道は、どのモデルのマスクも 1440×1080 で右に約2画素、下に約1〜2画素ずらして返す。実務の道（ブラウザの `@mediapipe/tasks-vision`、GPU delegate）のずれは1画素未満。#220 の 1080p の表は、ずれの分だけ大きく出ていた。

## 再現

```
ln -s GT_DIR data/gt1080        # greenscreen_gt.py --height 1080 の出力
python3 -I bench/browser/serve_latency.py OUT/NAME.json --mask-dir OUT/NAME &
agent/chrome-headless --dump-dom 'http://localhost:8765/bench/browser/greenscreen_masks.html#gt1080/NAME/GPU'
.venv/bin/python bench/eval_greenscreen.py data/gt1080 OUT/eval.json --models oracle_256,selfie_segmenter --masks gpu:selfie_segmenter=OUT/selfie_segmenter
```

モデルごとに上の2行（サーバーとブラウザ）を繰り返す。1モデル 163 フレームで約10秒。`#gt1080/NAME/CPU` にすると CPU delegate のマスクになる。

## ずれ

輪郭の向きごとの、0.5 の輪郭から正解の輪郭までの符号付き距離（1080p の画素。正は人の内側）。`oracle_256` の +0.7〜+0.8 が「ずれなし」の値（輪郭の画素を内側で数えるため）。モデルは `sg_gs_s2`。

| 道 | 人が右側の縁 | 人が左側の縁 | 人が下側の縁 | 人が上側の縁 |
| --- | --- | --- | --- | --- |
| Python の MediaPipe | +2.40 | −1.40 | +1.60 | −1.12 |
| ブラウザ CPU delegate | +2.40 | −1.40 | +1.60 | −1.12 |
| ブラウザ GPU delegate | +0.04 | +0.77 | +0.16 | +0.68 |

GPU delegate も、人の左の縁と上の縁が約 0.6〜0.7 画素外に出ている（マスクがわずかに大きい）。CPU の道のずれ（右に約2画素）と比べると小さいので、ここでは扱わない。

ブラウザの CPU delegate のマスクは、Python の MediaPipe と全指標で 0.0001 以内で一致した。256×256 の入力を渡すと、MediaPipe の出力は同じ重みの PyTorch の出力と最大 0.007 の差で一致する。ずれは入力の縮小か出力の引き伸ばしで入る。量は画像の左で約4画素、右で約1画素と位置で変わる（画素の中心の取り方の違いとみている。推測）。

## 結果（評価用2本まとめて、163 フレーム）

| モデル | edge_mae Python | edge_mae GPU | IoU Python | IoU GPU | 指の残る割合 Python | 指の残る割合 GPU |
| --- | --- | --- | --- | --- | --- | --- |
| oracle_256（床の目安） | 0.0979 | | 0.9973 | | 1.0000 | |
| selfie_segmenter | 0.2184 | 0.2099 | 0.9634 | 0.9633 | 0.9526 | 0.9483 |
| selfie_multiclass_256x256 | 0.1985 | 0.1898 | 0.9816 | 0.9831 | 0.9785 | 0.9795 |
| sg_gs_s0 | 0.1585 | 0.1358 | 0.9868 | 0.9900 | 1.0000 | 1.0000 |
| sg_gs_s2 | 0.1541 | 0.1347 | 0.9874 | 0.9902 | 1.0000 | 1.0000 |

30sec-hands だけでは、`sg_gs_s2` の edge_mae は Python 0.1740、GPU 0.1493（床の目安 0.1090）。動画ごとの全指標は `eval.md`。

## 読み方

- ずれの影響は生徒で大きい（`sg_gs_s2` で −0.019、元の selfie_segmenter で −0.009）。生徒の輪郭は鋭いので、2画素ずれると帯の中の誤差がそのまま増える
- 今の生徒は床の目安の 1.57 倍ではなく 1.38 倍（2本まとめて）。#222 の基準は GPU の列にする
- 指の残る割合と IoU は、道によってほとんど変わらない。#212〜#218 の結論（手の IoU、指）は動かない
- CPU delegate のずれは、実務でも GPU が使えないときに出る。ここでは記録だけにする
