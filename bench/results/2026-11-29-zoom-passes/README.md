# 2段のズームの背景の誤りはどこから来るか（#43）

前回（`2026-11-28-zoom-background`）、ズームが働く EasyPortrait の 115枚で、背景の誤りが 0.706% → 0.812% に増えた。この増分を、マスクの解像度の分と2回目の分に分け、2つの回の組み合わせ方を変えると指の生存率がどうなるかを見た。

`litert_masks.html` に経路を2つ足した。どちらもズームの経路と同じくフレーム解像度でマスクを書く。

- `first`: 2回目を捨て、1回目だけを書く
- `second`: 箱の中の2回目だけを書く（箱の外は背景）

## 1. 増分はほぼすべて2回目から来る

`bench/eval_zoom_background.py` で対にして比べた（EP 先頭 1,500枚のうちズームが働く 115枚）。

| 比較 | 背景の誤り | 画像ごとの対の差 |
| --- | --- | --- |
| 1回（256×256）→ `first`（フレーム解像度） | 0.7057% → 0.7061% | +0.0004 ± 0.0001 ポイント |
| `first` → ズーム | 0.7061% → 0.8121% | +0.1761 ± 0.0485 ポイント |

解像度の分は増分の約 0.2% にとどまる。前回「縁の誤りは解像度の違いから来るかもしれない」と書いた推論は外れだった。

## 2. 2回目は1回目より正確で、増分は `max` で両方の誤りを足すことから来る

箱の中だけで見ると、2回目は1回目より背景の誤りが少なく（0.978% → 0.956%）、再現率が高い（99.45% → 99.57%）。正解マスクとの IoU が最大になるずらしは、どちらの回も同じ (2, 0) 画素だった。2つの回の間に位置ずれはない。

## 3. 組み合わせ方を変えると指が減る

`combine.py` で組み合わせ方ごとに EP の 115枚を採点し、HaGRID peace 300（crop43）のマスクを書いて `bench/finger_core.py --masks` で指の生存率を測った。指の差は `max` との対で、`bench/compare.py` の `clustered_paired_se`（画像ごとのクラスタ）で SE を出した。

| 組み合わせ | EP の背景の誤り | EP の IoU | 指の生存率（1,422本） | `max` との差 | 減った / 増えた指 |
| --- | --- | --- | --- | --- | --- |
| `first`（1回目だけ） | 0.706% | 0.9786 | 0.9093 | −0.0295 ± 0.0057 | 42 / 0 |
| `max`（今の実装） | 0.811% | 0.9785 | 0.9388 | | |
| `replace`（箱の中は2回目だけ） | 0.690% | 0.9801 | 0.9248 | −0.0141 ± 0.0042 | 20 / 0 |
| `strict0.6`（箱の中は 2回目 ≥ 0.5 か 1回目 ≥ 0.6） | 0.734% | 0.9797 | 0.9304 | −0.0084 ± 0.0029 | 12 / 0 |
| `strict0.9` | 0.690% | 0.9801 | 0.9255 | −0.0134 ± 0.0041 | 19 / 0 |

- `max` は指の生存率 0.9388（#56 の値）を再現した。ハーネスの確かめになる。EP の `max` は 0.811% で、ブラウザのズームの 0.812% と少しずれる。ブラウザは確率のまま `min` をとってから書き、ここでは2つの回をそれぞれ画像の大きさに直してから閾値をかけるため
- 1回目の閾値を 0.6 に上げただけで 12本の指が消える。1回目だけが拾っている指は、確率 0.5〜0.6 の境目にあるものが多い
- 試したどの組み合わせでも、背景の誤りを減らすと指が減った。メイン指標は指なので、`max` を残す

全部の数字は `ep_table.txt` と `fingers_paired_vs_max.txt`。

## 再現

```
python3 -I bench/browser/serve_latency.py EP/first.json --mask-dir EP/first     # と chrome-headless …/litert_masks.html#ep/ids_head1500/whole/first
python3 -I bench/browser/serve_latency.py EP/second.json --mask-dir EP/second   # と …#ep/ids_head1500/whole/second
python3 -I bench/browser/serve_latency.py HG/first.json --mask-dir HG/first     # と …#hagrid/peace_300/crop43/first
python3 -I bench/browser/serve_latency.py HG/second.json --mask-dir HG/second   # と …#hagrid/peace_300/crop43/second
.venv/bin/python -I bench/results/2026-11-29-zoom-passes/combine.py data/easyportrait EP HG
PYTHONPATH=bench .venv/bin/python bench/finger_core.py OVERLAY --masks HG/combined_max $(sed 's|^|data/hagrid_v1/|' data/hagrid_v1/peace_300.txt) > fingers_max.jsonl
```

`second` は今回、ズームが働く 115枚の一覧（`ids_zoom115.txt`、`first.json` の `boxes` の鍵）で流した。`ids_head1500` で流しても、箱のない画像は使わないので結果は同じ。`first`/`second` の HaGRID の2回で `boxes` は一致した（147枚）。

2節の数字（箱の中だけの背景の誤りと再現率、ずらしの探索）は、org の `.cache/exp43_second.py`（使い捨て、公開していない）で出した。
