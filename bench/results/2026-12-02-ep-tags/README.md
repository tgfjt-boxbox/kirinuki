# EP 先頭 1,500枚の誤りをタグごとに見る（#126）

`bench/ep_tags.py` で、EasyPortrait 先頭 1,500枚（`ids_head1500.txt`）のマスクの誤りを、全体と、正解マスクから付けたタグごとに出した。定義はこれまでの `ep_errors.py` と同じで、確率を正解の大きさに BILINEAR で拡大して 0.5 で切り、FP と FN は全画素に対する割合、IoU は画像ごとの平均。対の差は最初の行（multiclass）との差で、± は画像についての SE。

タグ:

- `area`: 正解の人物の面積比。`<35%` 228枚、`35-50%` 730枚、`>=50%` 542枚
- `side`: 正解が左端か右端の列に触れるか。`cut_by_side` 1,262枚、`inside` 238枚。下端は 1,303枚（87%）が触れていて分け方として粗いので、今は見ない

## 置き場

| 名前 | 置き場（`.cache/` の下） | 出どころ |
| --- | --- | --- |
| multiclass | `zbg/gpu` | 学習前の multiclass、ブラウザ（LiteRT.js、WebGPU）の1回の経路（`litert_masks.html#ep/ids_head1500/whole/gpu`） |
| multiclass_zoom | `zbg/zoom` | 同じモデルの2段のズーム（`#ep/ids_head1500/whole/zoom`、2026-11-28-zoom-background）。ズームが働くのは 115枚だけ |
| sg_e0 | `zsg/ep_sg_e0` | 学習前の selfie_segmenter、PyTorch の経路 |
| student | `zsg/ep_sg_ft_e8_cos1e3_hard_s0_f16` | 今の selfie の生徒（#114 の 0/1 の正解、種0、float16 の重み、PyTorch の経路） |

4つとも 1,500枚そろっていた。multiclass と sg_e0 の全体の行は 2026-12-01-selfie-select の表と、student は 2026-12-01-selfie-hard-targets の `ep_errors.py 0` と、表示の桁まで一致する。multiclass の2つと selfie の2つは経路が違う（ブラウザと PyTorch）ので、その間の差は経路の差も含む。

## 読み取れること（`tags.txt`）

| | student − multiclass の IoU | sg_e0 − multiclass の IoU |
| --- | --- | --- |
| 全体 | −0.00618 ± 0.00066 | −0.00942 ± 0.00085 |
| `<35%` | −0.01386 ± 0.00277 | −0.02122 ± 0.00385 |
| `35-50%` | −0.00515 ± 0.00075 | −0.00881 ± 0.00101 |
| `>=50%` | −0.00435 ± 0.00097 | −0.00527 ± 0.00096 |
| `inside` | −0.01055 ± 0.00231 | −0.01660 ± 0.00327 |
| `cut_by_side` | −0.00536 ± 0.00065 | −0.00807 ± 0.00080 |

- student と sg_e0 は、どのタグでも IoU が multiclass より SE の2倍を超えて低い
- multiclass との IoU の差は、人物が小さい画像（`<35%`）で大きい。student では `<35%` と `>=50%` の差の開きが 0.0095 で、2つの SE を合わせた 0.0029 の3倍を超える。`inside` と `cut_by_side` の開き（0.0052、合わせた SE 0.0024）は2倍をわずかに超える程度
- student の FN はどのタグでも multiclass より多い（+0.105〜+0.187 ポイント、どれも SE の2倍超）。FP は `>=50%` の +0.079 ± 0.042 だけが差と言えず、ほかのタグでは多い。`<35%` では +0.331 ± 0.097 で、FN の +0.105 ± 0.019 より大きい
- sg_e0 は FP がどのタグでも multiclass より多い（+0.30〜+0.62 ポイント）。FN は `>=50%` の +0.030 ± 0.041 だけが差と言えない
- multiclass_zoom は全体の IoU で差と言えない（−0.00016 ± 0.00010）。`<35%` と `inside` では FP が増え（+0.053 ± 0.018、+0.045 ± 0.017）、IoU は SE の2倍をわずかに超えて下がる（−0.00124 ± 0.00059、−0.00111 ± 0.00055）。FP の増え方はどれも 0.1 ポイントに満たない
- 面積の境目 35% と 50% は、最初はほぼ3等分のつもりで選んだが、`<35%` は 228枚（15%）だった（3等分点は 41.7% と 51.0%）。人物が小さい裾を切り出すタグとして、そのまま使う。差がいちばん大きく出るのもこの裾。`<35%` の SE が大きいのは枚数のため

## 手順

```
# kirinuki/ から
C=../.cache
.venv/bin/python -I bench/ep_tags.py multiclass=$C/zbg/gpu multiclass_zoom=$C/zbg/zoom sg_e0=$C/zsg/ep_sg_e0 student=$C/zsg/ep_sg_ft_e8_cos1e3_hard_s0_f16 > bench/results/2026-12-02-ep-tags/tags.txt
```

`--json OUT.json` を付けると、画像ごとの IoU・FP・FN とタグを書き出す（約 480 KB、コミットしない）。

## 全部ブラウザの経路にそろえた表（#128）

上の表は、multiclass がブラウザ、selfie の2つが PyTorch の経路だった。selfie_segmenter と生徒のマスクも `litert_masks.html#ep/ids_head1500/whole/gpu/<モデル>` で出し（どちらも 1,500枚、errors 0。置き場は org の `.cache/z128/sg_gpu`、`st_gpu`）、同じ表を作った。`tags_browser.txt` は multiclass との差、`tags_browser_student_vs_sg.txt` は生徒と selfie_segmenter の差。

| | 生徒 − multiclass の IoU | selfie_segmenter − multiclass の IoU | 生徒 − selfie_segmenter の IoU |
| --- | --- | --- | --- |
| 全体 | −0.00709 ± 0.00068 | −0.00962 ± 0.00085 | +0.00253 ± 0.00059 |
| `<35%` | −0.01516 ± 0.00288 | −0.02035 ± 0.00376 | +0.00519 ± 0.00230 |
| `35-50%` | −0.00587 ± 0.00075 | −0.00904 ± 0.00101 | +0.00317 ± 0.00081 |
| `>=50%` | −0.00535 ± 0.00099 | −0.00589 ± 0.00101 | +0.00054 ± 0.00072 |
| `inside` | −0.01166 ± 0.00238 | −0.01720 ± 0.00329 | +0.00554 ± 0.00203 |
| `cut_by_side` | −0.00623 ± 0.00067 | −0.00819 ± 0.00079 | +0.00196 ± 0.00058 |

- 経路をそろえても、IoU の読み取りは変わらない。生徒も selfie_segmenter も、どのタグでも multiclass より SE の2倍を超えて低い
- FP は1つ変わる。生徒の `>=50%` の FP は、PyTorch の経路では multiclass と差と言えなかった（+0.079 ± 0.042）が、ブラウザの経路では +0.141 ± 0.042 で差になる。ブラウザの生徒は、どのタグでも multiclass より FP が多い
- 経路の差: 生徒はブラウザの方が PyTorch より IoU が −0.00091 ± 0.00018 低い（FP +0.036 ± 0.007 ポイント）。selfie_segmenter の経路の差は −0.00020（0.97045 と 0.97065）。生徒だけ経路の差が大きい理由は調べていない
- 生徒は selfie_segmenter より、`>=50%` を除く全タグで IoU が SE の2倍を超えて高い。FP は全タグで減り（−0.19〜−0.27 ポイント）、FN は人物が大きい画像で増える（`>=50%` で +0.146 ± 0.034）
