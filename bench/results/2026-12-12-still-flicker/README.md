# 正解なしで測るちらつき: 公開の手話の動画で（#259）

`bench/results/2026-12-12-flicker` の「偽のちらつき」は正解のアルファが要るので、非公開のグリーンバックの動画でしか測れなかった。
外の人が再現できる列にするため、正解なしで測れる **静止部分のちらつき**（`still_flicker`）を `bench/eval_flicker.py` に足し、CC0 の公開の動画4本で3つのモデルを測った。

## 結果

Wikimedia Commons の Ghana の手話の動画4本（CC0、下の「素材」）。それぞれの真ん中の連続する 300 フレーム（30fps）を、4:3 に中央で切り、640×480 に縮めた。マスクは `bench/browser/greenscreen_masks.html` の GPU delegate。Apple M5 Max、Chrome 159 headless。

| 静止部分のちらつき（‰、小さいほど良い） | selfie_segmenter | selfie_multiclass_256x256 | kirinuki（`npm/kirinuki.tflite`） |
| --- | --- | --- | --- |
| **4本の平均** | **1.87** | 2.22 | 3.37 |
| gsl-alphabets（上半身、手がカメラに近い） | **0.23** | 0.34 | 0.46 |
| gsl-bicycle（全身、横に自転車） | 2.22 | **1.63** | 6.10 |
| gsl-holidays（上半身） | 1.59 | **0.68** | 0.71 |
| gsl-states（上半身、途中に画の切り替え） | **3.45** | 6.22 | 6.21 |
| マスクが変わった画素（‰、参考） | 7.74 | 8.63 | 10.93 |

- **kirinuki は selfie_segmenter より +1.50‰ 多い**。30 組の塊で標準誤差 0.42、40 の塊のうち 30% でだけ少ない。multiclass は +0.34‰（標準誤差 0.35）で、差は見分けられない
- 4本のうち3本で kirinuki が selfie_segmenter より多い。どこで揺れたかを画素ごとに数えると、kirinuki の悪化は主に2か所: gsl-bicycle では**自転車の前輪**を人として出したり消したりする（10 回以上反転した画素が 17,735、selfie_segmenter は 6,244）。gsl-states では胴の下と腕の脇
- 実務に最も近い gsl-alphabets（上半身で、手をカメラに近づける）では、3つとも 0.5‰ 以下

グリーンバックの非公開の2本では、kirinuki が最も少なかった（下の表）。公開の4本では逆になる。人も部屋も服も違う動画で、学習のデータに近くない場面の揺れが表に出た。原因は別の Issue で調べる。

## 正解ありの物差しと比べた（グリーンバックの2本）

`still_flicker` が `false_flicker`（正解ありの偽のちらつき）と同じ向きを出すかを、正解のある2本で確かめた（`greenscreen.json`。マスクは `bench/results/2026-12-12-flicker` と同じもの）。

| | selfie_segmenter | selfie_multiclass_256x256 | kirinuki |
| --- | --- | --- | --- |
| false_flicker（正解あり） | 3.36 | 4.32 | **2.66** |
| still_flicker（正解なし） | 1.15 | 1.09 | **0.90** |

- kirinuki − selfie_segmenter: 正解ありで −21%（標準誤差 0.12‰）、正解なしで −22%（標準誤差 0.05‰）。同じ大きさになる
- multiclass − selfie_segmenter: 正解ありの +0.96‰ は1本（30sec-hands、+2.14）だけで決まっていて、もう1本は −0.22。正解なしでも動画ごとの向きは同じ（+0.16、−0.28）で、平均では見分けられない
- 正解なしの値は、正解ありの約3分の1。人が動いた所（映像が変わった所）の揺れは数えないので、その分を見落とす。マスクの反転のうち、映像は止まっていたのに正解も変わっていた分（本物の動きを誤って数えた分）は 0.08〜0.13‰ で、正解なしの値の 7〜15%

## 物差しの定義

- **静止部分のちらつき**: 隣り合う2フレームで、0.5 で切ったマスクが変わり、映像そのものは変わらなかった画素の割合（千分率）。「変わらなかった」は、640×480 の輝度を 5×5 でぼかし、差が 4 未満（255 段階）の画素。この割合は、4本のフレームの中央値で 86〜95%（320×180、ぼかしなしで数えた目安）
- 正解が要らないので、どの動画でも測れる。映像が止まっている所での揺れだけを数えるので、全体のちらつきより小さく出る
- 比べ方は `false_flicker` と同じ（同じフレームの組どうしの差、30 組の塊の標準誤差）
- 閾値は 2・4・8 を試して 4 にした。2 では止まった画素が約 7 割に減り、8 では本物の動きの混入が増える。どれでも kirinuki − selfie_segmenter の向きと大きさ（−19〜−22%）は変わらなかった（グリーンバックの2本）

## 素材

| 名前 | 動画 | ライセンス |
| --- | --- | --- |
| gsl-alphabets | https://commons.wikimedia.org/wiki/File:Alphabets_-_Ghanaian_Sign_Language.webm | CC0（作者 Uprising_Man、Own work） |
| gsl-bicycle | https://commons.wikimedia.org/wiki/File:Bicycle_in_Ghanaian_sign_language_interpretation.webm | CC0（同上） |
| gsl-holidays | https://commons.wikimedia.org/wiki/File:Public_Holidays_in_Ghana_-_sign_language_interpretation.webm | CC0（同上） |
| gsl-states | https://commons.wikimedia.org/wiki/File:Sovereign_States_in_Africa_-_Ghanaian_Sign_Language.webm | CC0（同上） |

元のファイルの URL と SHA-256 は `sources.tsv`。人が写るので、フレームやマスクはリポジトリに入れない（数字だけ）。

## 限り

- 4本とも同じ作者で、写る人は4人。場面の幅は狭い
- 1台、1つのブラウザ。GPU delegate のマスクは同じ入力に対して決まった値になるので、回数は1回
- 実務は 24fps、この動画は 30fps。隣り合うフレームの差は実務より少し小さい

## 再現

```
bench/results/2026-12-12-still-flicker/run.sh   # 動画を取り、SHA-256 を確かめ、data/gsl300 を作る。続きの手順を表示する
```

ページは `models/NAME.tflite` を読む。kirinuki は `NAME=hyb3bw4_384_s3`（`npm/kirinuki.tflite` と同じファイル）で取った。
