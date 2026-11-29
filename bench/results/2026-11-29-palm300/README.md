# palm 300 での指の生存率（#43）

目標1の判定は peace 300 だけで行ってきた。手を広げた形（palm）でもズームが指を増やすかを確かめるため、palm の評価の一覧を 100枚から 300枚に増やした。

## 一覧の作り方

`scripts/fetch_hagrid.sh palm 300`。並べた先頭から、学習の一覧（`data/hagrid_v1/train_500.txt`）にある名前を飛ばして 300枚を取る。palm の先頭 300枚のうち 200枚は学習の一覧に入っていたため、この除外が要った。今ある評価の一覧（peace 300、palm 100、rock 100）は、直したスクリプトで作り直しても同じになった。`scripts/train_list.py` は評価の一覧を除いて学習の一覧を作るが、palm 300 で足した名前は学習の一覧より後ろにあるので、学習の一覧も変わらない。

## 結果（HaGRID palm 300、crop43、1,554本）

| 経路 | 指の生存率 |
| --- | --- |
| MediaPipe の multiclass | 0.8211 |
| LiteRT.js の multiclass、1回（`gpu`） | 0.8172 |
| LiteRT.js の multiclass、2段のズーム（`zoom`） | 0.8565 |

- ズームと1回の対の差は +0.0393 ± 0.0070（画像のクラスタの SE）。増えた指 61本、減った指 0本。ズームは 143枚で働いた
- peace（0.909 → 0.939）と同じ向きで、palm でもズームは multiclass より指を残す
- palm は peace より生存率が低い（0.82 前後）。指を広げた細い隙間が残りにくいためと見ている（推測、未確認）

## 再現

```
scripts/fetch_hagrid.sh palm 300
python3 -I bench/browser/serve_latency.py OUT.json --mask-dir DIR    # と chrome-headless …/litert_masks.html#hagrid/palm_300/crop43/zoom（1回は …/gpu）
PYTHONPATH=bench .venv/bin/python bench/finger_core.py OVERLAY --masks DIR $(sed 's|^|data/hagrid_v1/|' data/hagrid_v1/palm_300.txt) > fingers.jsonl
.venv/bin/python bench/finger_summary.py fingers.jsonl > summary.json
```
