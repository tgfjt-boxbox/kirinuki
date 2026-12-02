# WASM 1スレッドの物差しを GPU の canvas で測り直した（#140）

#138 で `litert.html` の既定を GPU の canvas にした。#124 の WASM 1スレッドの物差し（`2026-12-02-wasm-1thread/`）は CPU の canvas で測っていた。

`litert.html#static/1/f16/<モデル>/LITERT_WASM_COMPOSITE`。3モデルを交互に3巡。1回100フレーム。errors 0、スレッド数は 1。集計は `python3 summarize.py`（`summary.tsv`）。

| モデル | 合成込みの p95（3回の中央値） | multiclass に対する比 | CPU の canvas（#124） |
| --- | --- | --- | --- |
| selfie_multiclass_256x256 | 116.9 ms | 1.000 | 117.1 ms |
| selfie_segmenter | 4.3 ms | 0.037 | 5.2 ms（0.044） |
| sg_ft_e8_cos1e3_hard_s0 | 4.4 ms | 0.038 | 5.2 ms（0.044） |

- 軽いモデルだけが約 0.9 ms 速くなった。multiclass はほぼ動かない。CPU の canvas の負担はモデルによらず約 1 ms で、推論が 115 ms の multiclass では見えない（推論）
- 生徒の範囲は 4.3〜5.0 ms。1巡だけ 5.0 ms がある
- 生徒は selfie_segmenter と同じ構造なので、速さも同じという #124 の結論は変わらない
