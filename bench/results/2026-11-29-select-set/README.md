# 種を選ぶための選択用のセット（#78）

#47 の8エポックの fine-tune（mc_ft_e8）は、種0・1・2を評価セット（peace 300、palm 300）で比べて種0を候補にした。評価セットで選ぶと、選んだモデルの値は楽観的に出る。そこで、学習にも評価にも使っていない HaGRID の画像で選択用のセットを作り、3つの種を測り直した。すべてブラウザ（LiteRT.js、WebGPU、1回の経路 `gpu`）のマスク。

## 結果

| 指の生存率 | multiclass | 種0 | 種1 | 種2 |
| --- | --- | --- | --- | --- |
| select_peace_300（1,462本） | 0.9090 | **0.9466** | 0.9350 | 0.9254 |
| peace_300（評価、1,422本） | 0.9093 | **0.9529** | 0.9437 | 0.9339 |
| select_palm_300（1,533本） | 0.7997 | **0.8721** | 0.8545 | 0.8480 |
| palm_300（評価、1,554本） | 0.8172 | **0.8996** | 0.8726 | 0.8591 |

| 対の差（± は画像を単位にした標準誤差） | select peace | 評価 peace | select palm | 評価 palm |
| --- | --- | --- | --- | --- |
| 種0 − multiclass | +0.0376 ± 0.0068 | +0.0436 ± 0.0074 | +0.0724 ± 0.0091 | +0.0824 ± 0.0099 |
| 種1 − 種0 | −0.0116 ± 0.0042 | −0.0091 ± 0.0040 | −0.0176 ± 0.0049 | −0.0270 ± 0.0053 |
| 種2 − 種0 | −0.0212 ± 0.0048 | −0.0190 ± 0.0050 | −0.0241 ± 0.0054 | −0.0405 ± 0.0075 |
| 種2 − 種1 | −0.0096 ± 0.0047 | −0.0098 ± 0.0045 | −0.0065 ± 0.0037 | −0.0135 ± 0.0061 |

- **順位は両方のセットで同じ**（種0 > 種1 > 種2）。種0が種1・2より上なのは、選択用のセットでも標準誤差の2倍を超える。種0は評価セットの偶然で選ばれたのではない
- **伸びは選択用のセットの方が少し小さい**。種0 − multiclass は peace で −0.006、palm で −0.010。2つのセットは別の画像なので、この差の標準誤差は約 0.010〜0.013 で、有意ではない。評価セットの値に楽観の上乗せがあるとしても、この大きさ以下（推測）
- palm は multiclass の値そのものがセットで 0.017 違う（0.7997 と 0.8172）。セットをまたいで生存率を比べず、同じセットの中の対の差で比べる

## 道具

- `scripts/select_list.py CLASS...` が `data/hagrid_v1/select_<class>_300.txt` を作る。どの一覧にもない名前を、名前順で先頭から取る。学習の一覧（各クラス先頭 500枚）より後ろから取るので、`train_list.py` を走らせ直しても `train_500.txt` は変わらない（確かめた）。ほかの一覧との重なりは0
- `bench/finger_paired.py LIST 名前=マスクの置き場…` が、同じ指で全モデルの生存率と、すべての組の対の差を出す。`results/2026-11-29-mc-ft-e8/seeds.py` の SETS を書き換える代わりに使う。評価セットで `seeds.txt` の値が4桁まで一致した（`peace_300.json`、`palm_300.json`）

## 再現

```
python3 -I scripts/select_list.py peace palm
python3 -I bench/browser/serve_latency.py OUT.json --mask-dir DIR --port P   # と chrome-headless …/litert_masks.html#hagrid/select_peace_300/crop43/gpu/mc_ft_e8
MPLCONFIGDIR=$TMPDIR/mpl PYTHONPATH=bench .venv/bin/python bench/finger_paired.py select_peace_300 base=DIR e8s0=DIR e8s1=DIR e8s2=DIR --json select_peace_300.json
```

マスクは org の `.cache/zsel/<peace|palm>_<モデル>/` にある（git の外）。
