# gpu の経路の縮小を、モデルが学習で見た縮小にそろえる（#132）

#130 で、`litert_gpu.js` の `gpuSegmenter` はフレームを 256×256 に縮めるとき、出力の1画素につき入力を bilinear で1点だけ採ると分かった。EP の 1440×1920 では間の画素を読み飛ばし、生徒の IoU が CPU で縮める経路より下がっていた。

## 変えたこと

- 前処理のシェーダーに、出力の1画素が覆う入力の範囲を n×n 点（n は縮小率の切り上げ）の bilinear で平均する縮小を足した
- どちらの縮小を使うかはモデルで決める（`litert_core.js` の `areaResize`）。Google の2つ（`selfie_multiclass_256x256`、`selfie_segmenter`）は MediaPipe と同じ1点の bilinear のまま。それ以外（この repo で学習した生徒）は面積の平均。生徒は `train/run.py` の PIL `Image.BILINEAR`（縮小では範囲を広げて平均する）で学習している

## 1. 面積の平均で、生徒の gpu の経路が cpu の経路に追いつく（EP 先頭 1,500枚）

`litert_masks.html#ep/ids_head1500/whole/gpu/<モデル>`、どれも errors 0。`bench/ep_tags.py` で、基準は cpu の経路（#130 のマスク）。

| モデル | 前の gpu − cpu の IoU | 面積の平均の gpu − cpu の IoU |
| --- | --- | --- |
| 生徒 `sg_ft_e8_cos1e3_hard_s0` | −0.00087 ± 0.00014 | **−0.00000 ± 0.00005** |
| selfie_segmenter | −0.00038 ± 0.00020 | +0.00001 ± 0.00007 |
| multiclass | +0.00007 ± 0.00015 | −0.00006 ± 0.00008 |

生徒の FP の差も +0.034 ± 0.005 ポイントから +0.0006 ± 0.0018 ポイントに消えた（`ep_student.txt`）。この表の selfie_segmenter と multiclass は、面積の平均を全モデルにかけた試しの数字（`ep_selfie_segmenter.txt`、`ep_multiclass.txt`）。

## 2. 全モデルにかけると multiclass の指が減る（HaGRID peace_300）

`litert_masks.html#hagrid/peace_300/crop43/<gpu|zoom>/<モデル>`（640×480 から縮めるので n は 3×2）。`bench/finger_paired.py peace_300`、1,422本。

| | 前 | 面積の平均 | 差 |
| --- | --- | --- | --- |
| multiclass 1回 | 0.9093 | 0.9044 | −0.0049 ± 0.0027（得 3、失 10） |
| multiclass ズーム | 0.9388 | 0.9332 | −0.0056 ± 0.0028（得 2、失 10） |
| 生徒 1回 | 0.9248 | 0.9325 | **+0.0077 ± 0.0029**（得 12、失 1） |

（`peace300_area_for_all.txt`）。前の gpu の経路の multiclass は MediaPipe と一致している（`litert.html` の `gpu_mask_agreement_vs_mediapipe` は person IoU 0.9998）。基準は実務の構成（MediaPipe）なので、それより低くなる縮小を基準にかけない。各モデルが学習のときに見た縮小を好む、という見立てで、Google のモデルの学習の縮小は確かめていない（推論）。

## 3. モデルごとに選んだ最終の形

`peace300_per_model.txt`。

- multiclass の 1回とズームのマスクは、前の gpu の経路と 300枚すべてで1バイトも違わない。指は 0.9093、0.9388 のまま
- 生徒のマスクは 2 の面積の平均の版と 300枚すべてで同じ。指は 0.9325（前より +0.0077 ± 0.0029）。1 の EP の数字もこの形の数字
- 生徒の `gpu_mask_agreement_vs_mediapipe` は person IoU 0.9997 から 0.9922 に下がった。MediaPipe が生徒を1点の bilinear で動かすためで、期待どおり

## 4. 速さ（`litert.html#static/1/f16/<モデル>/LITERT_WEBGPU_GPUPRE_COMPOSITE,LITERT_WEBGPU_ZOOM_ALWAYS_COMPOSITE`）

main（`git worktree` の別の置き場）とブランチを交互に読み込んだ。生徒は4巡、multiclass は2巡。1回の読み込みで100フレーム。集計は `python3 summarize.py`（`summary.tsv`）。

| モデル | 経路 | main の p95（中央値） | ブランチの p95（中央値） |
| --- | --- | --- | --- |
| 生徒 | 1回、読み出し込み | 2.5 ms | 2.5 ms |
| 生徒 | ズーム毎回、読み出し込み | 3.6 ms | 3.75 ms（3.7〜4.2） |
| multiclass | 1回、読み出し込み | 4.1 ms | 4.1 ms |
| multiclass | ズーム毎回、読み出し込み | 7.0 ms | 7.05 ms |

- 生徒のズーム毎回で +0.15 ms。終わりの条件（0.3 ms 以内）に入る。1巡だけ 4.2 ms があり、ほかの3巡は 3.7〜3.8 ms
- 入力は 640×480 なので1画素あたり6点。1080p のフレームでは点が増える（1920/256 → 8×5 = 40点）。この大きさでは測っていない
