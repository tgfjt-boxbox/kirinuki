# fine-tune した multiclass を tflite に書き戻し、ブラウザで動かす（#47）

`train/tflite_export.py` は、`--init multiclass` の学習結果（`student.pt`）を元の `selfie_multiclass_256x256.tflite` に書き戻す。学習する重みはすべて元のグラフの float32 のテンソルなので、各テンソルのバッファのバイト列を同じ大きさで上書きする。グラフ、形、演算は変えない。

## 書き戻しが正しいことの確かめ

- 元の重みをそのまま書き戻すと、元のファイルとバイト単位で一致した（181 テンソル）
- `mc_ft_e3`（fine-tune 3エポック）を書き出したファイルを MediaPipe で動かし、PyTorch の fine-tune 済みモデルと比べた。HaGRID 8枚と EasyPortrait 6枚で、クラス確率の差は最大 7.2e-6、argmax はすべて一致した
- 書き出したファイルは元のファイルと 11,370,197 バイトが違う（重みが入れ替わっている）

## ブラウザ（LiteRT.js、WebGPU）での指の生存率

`litert_masks.html` のハッシュの5番目の欄でモデルを選べるようにした（`models/<名前>.tflite`、省略すると multiclass）。HaGRID peace 300（crop43、1,422本）。

| 経路 | multiclass | mc_ft_e3 | 対の差（画像のクラスタの SE） | 増えた / 減った指 |
| --- | --- | --- | --- | --- |
| 1回（`gpu`） | 0.9093 | 0.9121 | +0.0028 ± 0.0047 | 19 / 15 |
| 2段のズーム（`zoom`） | 0.9388 | 0.9367 | −0.0021 ± 0.0046 | 11 / 14 |

3エポックの fine-tune は、ブラウザでも誤差の範囲を出ない。predict.py の経路での +0.008（0エポックとの差）と同じ向きだが、小さい。fine-tune の条件を詰めるのは次の作業。

## 再現

```
.venv/bin/python -I train/tflite_export.py ../.cache/train-out/mc_ft_e3 models/mc_ft_e3.tflite IMAGE...
python3 -I bench/browser/serve_latency.py OUT.json --mask-dir DIR     # と chrome-headless …/litert_masks.html#hagrid/peace_300/crop43/gpu/mc_ft_e3
PYTHONPATH=bench .venv/bin/python bench/finger_core.py OVERLAY --masks DIR $(sed 's|^|data/hagrid_v1/|' data/hagrid_v1/peace_300.txt) > fingers.jsonl
```

対の差は `kept` を (画像, 手, 指) で突き合わせ、`bench/compare.py` の `clustered_paired_se` で出した（`fingers_paired.txt`）。
