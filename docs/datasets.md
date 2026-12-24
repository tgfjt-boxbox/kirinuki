# 人物セグメンテーション用データセット候補（2026-11-25 調査）

目的: 学習と評価に使えるデータセットを、ライセンス付きで洗い出す。
区分:
- **学習可**: 公開するモデルの学習に使ってよい（商用利用の禁止がない）
- **評価のみ可**: 研究・非商用に限られる、またはライセンスがはっきりしない。#23 の方針で、これらは評価にも使わない
- **使わない**

「確認元」が一次情報（配布元の README や規約の PDF）のものは ✅、二次情報（ミラー・検索結果）だけのものは ⚠️ とする。

## 使っているデータとモデルの商用可否（#23、2026-11-26 13:00 の実行で確認）

方針: 学習にも評価にも、商用で使えるものだけを使う。ライセンス文書と、作者の論文や README の記述が食い違うときは、厳しい方に従う（AGENTS.md）。

| 対象 | 使い方 | ライセンス | 商用についての原文 | 表示と継承の義務 | 判断 | 出典 |
| --- | --- | --- | --- | --- | --- | --- |
| MediaPipe `selfie_multiclass_256x256` | 比較の基準 | Apache 2.0 | モデルカードに "LICENSED UNDER Apache License, Version 2.0"。Apache 2.0 は商用を許す | 再配布するときはライセンス文と NOTICE を付ける | 使う | `research/modelcards/multiclass.pdf` |
| MediaPipe `selfie_segmenter`（square と landscape） | 比較の基準 | Apache 2.0 | 同上（1枚のカードに2つのモデル） | 同上 | 使う | `research/modelcards/selfie.pdf` |
| MediaPipe HandLandmarker | 指の芯をつくる | Apache 2.0 | 同上 | 同上 | 使う | `research/modelcards/hand.pdf` |
| EasyPortrait | 人物 IoU の評価。学習の候補 | CC BY-SA 4.0 を書き直した独自の文書 | 文書に "commercial" の語はなく、制限もない。論文（arXiv 2304.13509v3）にもライセンスと商用の記述はない | 出典の表示、変更の表示。改変物は同じ条件か BY-SA 互換のライセンスで出す | 使う（重みの扱いは下の論点1） | [license/en_us.pdf](https://github.com/hukenovs/easyportrait/blob/master/license/en_us.pdf)、https://arxiv.org/abs/2304.13509 |
| Open Images V7 | 手の領域の補助評価 | アノテーションは CC BY 4.0、画像は CC BY 2.0 として登録 | どちらも商用を許す。画像のライセンスは1枚ずつ利用者が確かめる | 出典の表示 | 使う | [factsfigures_v7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) |
| HaGRID v1 | 指の生存率の評価 | EasyPortrait と同じ形式の独自の文書（BY-SA 相当） | 文書に "commercial" の語はなく、制限もない。論文（arXiv 2206.08219）にもライセンスと商用の記述はない | EasyPortrait と同じ | 使う | [license/en_us.pdf](https://github.com/hukenovs/hagrid/blob/Hagrid_v1/license/en_us.pdf)、https://arxiv.org/abs/2206.08219 |
| HaGRID v1 の 384p ミラー（`cj-mills/hagrid-sample-30k-384p`） | HaGRID v1 の取得経路 | CC BY-SA 4.0 と表示 | ミラーの README は `cc-by-sa-4.0` と表示するだけ。元の v1 の文書は BY-SA 相当の独自の文書なので、厳しい方として元の文書の条件に従う。v1 の配布元は今日も応答しない | v1 と同じ | 使う | https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p |
| HaGRID 2.0 と HaGRIDv2 | なし | 文書は v1 と同じ | 論文（arXiv 2412.01508v1）に "We release the dataset under a public license for non-commercial use in research purposes" | — | **使わない**（評価にも）。厳しい方の論文に従う | https://arxiv.org/html/2412.01508v1 |
| IPN Hand（videos01 のうち 26 本） | 実際の動画での箱の遅れとずらしの評価（#188） | CC BY 4.0（データと注釈） | README の License の節に "the data and annotations of the IPN Hand dataset are licensed under a Creative Commons Attribution 4.0 License"。プロジェクトページと論文要旨にも研究限定や非商用の文言はない | 出典の表示。CC BY 4.0 は肖像権を許諾しないので、フレームやマスクは公開リポジトリやレポートに載せない | 使う（手元の評価。npm の動画用の重みの学習に使ったのは #292〜#338 の間だけ） | https://github.com/GibranBenitez/IPN-hand 、https://gibranbenitez.github.io/IPN_Hand/ 、https://arxiv.org/abs/2005.02134 |
| Wikimedia Commons の Ghana の手話の動画4本（`bench/results/2026-12-12-still-flicker/sources.tsv`） | 正解なしのちらつきの評価（#259） | CC0 | 各ファイルのページに CC0 1.0（作者の Own work）。CC0 は商用を含めて条件を付けない | なし。CC0 は肖像権を放棄しないので、フレームやマスクは公開リポジトリやレポートに載せない | 使う（手元の評価だけ） | 各ファイルの Commons のページ（`bench/results/2026-12-12-still-flicker/README.md` の素材の表） |
| 公開素材 `office-peace.png` | 目で見る確認用 | ChatGPT で生成した画像 | OpenAI の利用規約に "you ... own the Output. We hereby assign to you all our right, title, and interest, if any, in and to Output" | なし | 使う | https://openai.com/policies/row-terms-of-use/（Effective: January 1, 2026） |
| FLUX.2 klein 4B（`black-forest-labs/FLUX.2-klein-4B`、リビジョン `e7b7dc27`）で生成した画像 | 学習の画像（#331）。プロンプトと種は `train/gen.py` が 1 枚ずつ記録する | モデルは Apache 2.0 | モデルカードに `license: apache-2.0`、"Open weights available for commercial use under the Apache 2.0 license"。Apache 2.0 は出力に条件を付けない。同じ系列の 9B は非商用なので使わない | なし（モデルを再配布するときだけライセンス文を付ける。画像は自分で作ったものとして扱う） | 使う。生成モデルの学習データの出どころは確かめられない（#331 に書いた） | https://huggingface.co/black-forest-labs/FLUX.2-klein-4B （2026-12-18 に確認） |
| PD12M（`Spawning/PD12M`）のうち、画像の `license` が CC0 で `source` が Wikimedia Commons の人物の写真 | 学習の画像（#363）。一覧は `data/pd12m/train_8465.tsv` | 画像は CC0 1.0（1枚ごとの列）。メタデータは CDLA-Permissive-2.0 | CC0 は商用を含めて条件を付けない。CDLA の 3.1 は "This agreement does not impose any restriction or obligations with respect to the use, modification, or sharing of Results"、5.4 は Results の例に machine learning models を挙げる | なし（メタデータそのものを配るときだけ CDLA の本文を付ける）。CC0 は肖像権を放棄しないので、画像とマスクは公開リポジトリやレポートに載せない | 使う。パブリックドメインマークの行と、ライセンスが空の行は使わない | https://huggingface.co/datasets/Spawning/PD12M 、https://cdla.dev/permissive-2-0/ （2026-12-24 に確認） |
| SAM 2.1 large（`sam2.1_hiera_large.pt`） | 正解の判定（`train/adjudicate.py`、#363） | Apache 2.0 | Apache 2.0 は商用を許す | 重みは配らない | 使う | https://github.com/facebookresearch/sam2 |

- 生成した画像の正解は `train/teacher.py`（先生 `zr75`、#335）が付ける。使うモデルは selfie_segmenter・selfie_multiclass・HandLandmarker（どれも Apache-2.0）だけで、微調整しない
- HaGRID 2.0 で出していた指の生存率は、v1 で測り直した（`docs/baselines.md`）。2.0 の画像を取るスクリプトは v1 に置き換えた
- v1 のミラーは train_val 分割から取っている。v1 を学習に使う段になったら、評価に使った名前（`data/hagrid_v1/peace_300.txt` と、#37 の `palm_100.txt`、`one_100.txt`、`two_up_100.txt`、`ok_100.txt`、`rock_100.txt`）を学習から外す
- 種・エポック・レシピを選ぶときは、学習にも評価にも使わない選択用の一覧（`select_peace_300.txt`、`select_palm_300.txt`、#78）で選ぶ。`peace_300` と `palm_300` は、選んだあとの報告にだけ使う。選択用の一覧は `scripts/select_list.py` が作り、`scripts/train_list.py` は学習の一覧からこれも外す
- 商用で使えないものはベンチマークと評価のスクリプトに残っていない（`git grep` で確認）。下の候補表の「評価のみ可」は、方針が変わる前の区分。商用で使えないものは、評価にも使わない

## 候補表

| データセット | 中身 | 規模 | ライセンス | 区分 | 確認元 |
| --- | --- | --- | --- | --- | --- |
| **EasyPortrait** | ビデオ会議を想定した室内のポートレート。person・skin・眉・目・唇・歯など9クラス | v1: 2万枚（学習1.4万/検証0.2万/テスト0.4万）、v3: 4万枚 | CC BY-SA 4.0 を書き直した独自ライセンス（"not a Creative Commons license"）。商用の禁止はない。**派生物（Adapted Material）は BY-SA 互換のライセンスで出す必要がある** | 学習可（条件付き。下の論点1） | ✅ [license/en_us.pdf](https://github.com/hukenovs/easyportrait/blob/master/license/en_us.pdf) |
| **Open Images V7**（Person と Human hand などのマスク） | 一般写真。インスタンスマスクは 350 クラス・280万件 | 大きい | アノテーションは Google が CC BY 4.0。画像は CC BY 2.0 として登録（1枚ずつの確認は利用者の責任） | 学習可 | ✅ [factsfigures_v7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) |
| **P3M-10k** | 顔をぼかしたポートレート＋手作業のアルファマット | 10,421枚（学習9,421 / P3M-500-P / P3M-500-NP） | 配布規約に「MIT license」と明記。画像の著作権は元の所有者にあり、「free use license」のサイトから集めたとされる（サイト名はない）。規約は研究の支援を目的とうたう | 保留（MIT はマットだけにかかり、画像の権利が確かめられない。2026-12-01 に区分を下げた） | ✅ [配布規約 PDF](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf) |
| **COCO**（person のマスク） | 一般写真 | person が約26万件 | アノテーションは CC BY 4.0。画像は Flickr の規約と、1枚ごとのライセンスに従う（NC のものも混ざる） | 学習可（画像ごとのライセンスで NC を除く） | ⚠️ 二次情報のみ |
| **AISegment Matting Human** | 半身ポートレート 600×800 ＋ マット | 34,425枚 | README にライセンスの記載がない。ミラー（HF、Dataset Ninja）は MIT と表示しているが根拠がない。元画像は Flickr・百度・淘宝 | 評価のみ可 | ✅ README に記載がないことを確認 |
| **Supervisely Person** | 人物マスク（Pexels の画像） | 5,711枚 | 「non-commercial purposes」に限る | 評価のみ可 | ✅ [README](https://github.com/supervisely-ecosystem/persons) |
| **PPM-100** | ポートレートのマット（評価用） | 100枚 | マットは CC BY-NC-SA 4.0 | 評価のみ可 | ⚠️ |
| **PP-HumanSeg14K** | ビデオ会議の映像から切り出したもの | 約1.4万枚 | データ自体のライセンスが見つからない（ローダーのコードは Apache 2.0） | 評価のみ可（要確認） | ⚠️ |
| **VideoMatte240K** | 動画のマット（グリーンバック）。人物全体で、手のラベルはない | 484本・240,709フレーム | プロジェクトページに「All datasets are licensed for commercial and non-commercial purposes」、商用の製品で使うときは調査フォームの記入を求める（2026-12-01 の調査で確認。フォームは未記入） | 保留（フォームの記入は人間に確認する） | ✅ [project page](https://grail.cs.washington.edu/projects/background-matting-v2/) |
| **HaGRID**（手） | 手のジェスチャー（bbox。マスクではない）。v1 は FullHD、主に屋内でカメラから 0.5〜4m の距離で撮った画像、18クラス（`peace` を含む） | v1: 552,992枚（716GB）。各クラス100枚の subsample が 2.5GB | CC BY-SA 4.0 を書き直した独自ライセンス（"not a Creative Commons license"）。EasyPortrait と同じ GitHub アカウント（hukenovs）が配布し、同じ形式の文書。商用の禁止はない。派生物は BY-SA 互換のライセンスで出す | 指の評価用（#12） | ✅ [license/en_us.pdf](https://github.com/hukenovs/hagrid/blob/Hagrid_v1/license/en_us.pdf)（2026-11-25 23:17 に確認） |
| **EgoHands**（手） | 一人称視点の手のマスク | 4,800枚 | 公式ページ（アーカイブ）にライセンスはなく「論文を引用すれば使ってよい」とだけある。CC BY 4.0 と表示するミラー（Roboflow）は bbox 版で、元にない権利は与えられない | 使わない（作者に確かめるまで） | ✅ 2026-12-01 |
| **HOF**（Hand-Over-Face） | 顔の前の手のマスク | 約300枚 | 注釈は MIT。画像はネットから集めたもので、画像の権利は与えられていない | 使わない | ✅ [repo](https://github.com/aurooj/Hand-Segmentation-in-the-Wild) |
| **GTEA / EGTEA Gaze+**（手） | 調理の一人称視点の手のマスク | 約1.5万個 | ライセンスの記載なし（"All Rights Reserved"） | 使わない | ✅ 2026-12-01 |
| **Ego2Hands**、**11k Hands** | 手のマスク | — | 研究・非商用に限る | 使わない | ✅ 2026-12-01 |
| DAVIS 2017（ちらつきの評価） | 動画の物体マスク | 150本 | 今回は確かめられなかった | 保留（要確認） | — |
| LIP / CelebAMask-HQ / SA-1B など | — | — | 研究用途に限る | 使わない（学習）。必要なら評価だけ | 記憶ベース。使う段で確認する |

## 論点

1. **EasyPortrait の ShareAlike**: 学習したモデルの重みが「Adapted Material」にあたるかは、解釈が分かれる。安全側に倒すなら、EasyPortrait を学習に使ったモデルは CC BY-SA 4.0（または互換ライセンス）で公開する。npm パッケージのコード（MIT など）とモデルの重み（CC BY-SA）でライセンスを分ければ両立できる。→ 人間に相談する。
2. **手の IoU**: EasyPortrait には手のクラスがない（person に含まれる）。
   - **訂正（2026-11-25 13:28 の実行で確認）**: Open Images V7 のセグメンテーションの対象350クラス（`classes-segmentation.txt`）に Human hand は入っていない。手は bbox だけ。検証・テスト分割の手のマスクは0個だった
   - 代わりの案: Open Images の person 系マスク（Person / Man / Woman / Boy / Girl）と Human hand の bbox を組み合わせ、「手の bbox の中での person マスクの IoU」を手の領域の IoU とする。テスト分割で、手の bbox が person マスクの人物の bbox に収まる例は1,229個（753枚）、検証分割で408個（256枚）
   - 12例を目視した（作業ログの画像。リポジトリには入れていない）。9〜10例はマスクの輪郭が指に沿っていた。1例は、マスクのない別の人物の手だった。bbox の包含だけでは足りないので、「手の bbox の中で person マスクが一定の割合以上を占める」条件を足す
   - **確定（同じ実行）**: `bench/openimages_hand_index.py` で、テスト分割の手の bbox 2,630個（person マスクのある753枚）について、person マスクの和が bbox を覆う割合を出した（`data/openimages/hand_eval_index_test.csv`）。分布は二山で、0.1 未満が1,461個、0.5 以上が973個。目視で外れだった例は 0.0、良かった11例はすべて 0.5 以上。**しきい値 0.3 で 1,065個（617枚）**を手の領域のテストセットにする
   - 限界: 手が自分の体の前にある例（被覆率 1.0 付近、314個）は、bbox の中がほぼ全部 person なので指の輪郭の精度をあまり測れない
   - 注意: Open Images はビデオ通話の映像ではなく一般の写真。手の領域の IoU は、ドメインが違う補助の指標として扱う
3. **テストセットの案**: ビデオ会議という用途に最も近いのは EasyPortrait のテスト分割（4,000枚）。メイン指標の mIoU はここで測り、Open Images の person ＋ hand を補助のテストセットにする案が有力。MediaPipe のモデルが学習に何を使ったかは非公開なので、どのテストセットでもデータの重なりは確かめられない。

## 見かけた関連研究

- arXiv 2611.14558「Selecting Person Segmentation Models for Real-Time Video Call Backgrounds on the CPU」（2026年11月）。CPU でのビデオ通話用モデル選定。ブラウザ（WebGPU）での比較とは違うが、比較表を作るときに必ず読む。

## 出典

- EasyPortrait: https://github.com/hukenovs/easyportrait 、https://huggingface.co/datasets/gofixyourself/EasyPortrait 、https://arxiv.org/abs/2304.13509
- Open Images V7: https://storage.googleapis.com/openimages/web/factsfigures_v7.html
- P3M-10k: https://github.com/JizhiziLi/P3M
- Supervisely Person: https://github.com/supervisely-ecosystem/persons
- AISegment: https://github.com/aisegmentcn/matting_human_datasets
- PPM-100: https://github.com/ZHKKKe/PPM
- HaGRID: https://github.com/hukenovs/hagrid
- PP-HumanSeg: https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.8/contrib/PP-HumanSeg
- BackgroundMattingV2: https://github.com/PeterL1n/BackgroundMattingV2
- MediaPipe モデル: `https://storage.googleapis.com/mediapipe-models/image_segmenter/<name>/...` から HTTP 200 で取得できることを確認（multiclass float32 は約16MB、landscape float16 は約250KB）

## HaGRID のライセンスの確認（2026-11-25 23:17）

- `Hagrid_v1` ブランチと `master` ブランチの `license/en_us.pdf` は、SHA-256 が同じ（`14f4845e…4d22`）。同じライセンスの文書
- 文書は CC BY-SA 4.0 の書き直しで、非商用の制限は無い。条件は、出典の表示、変更したことの表示、派生物を同じ条件か BY-SA 互換のライセンスで出すこと
- `Hagrid_v2` の README も、同じ PDF を指している。#1 のコメントにある「v2 は非商用研究に限る」は、この README と PDF からは確かめられなかった。v1 を使う方針は変えない
- 配布元のストレージ（sbercloud）は、この日の確認では HTTP 502 を返した。取得は次の回で試す

## HaGRID の取得元（2026-11-26 09:05）

- v1 の README にある取得先（`n-usr-2uzac.s3pd12.sbercloud.ru` と `n-ws-620xz-pd11.s3pd11.sbercloud.ru`）は、プロキシの CONNECT が 502 で失敗した。前日と同じ結果
- いまの README が指す取得先（`rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru`）は応答する。HTTP Range も使える
- ここにあるジェスチャー別の zip（`hagrid_dataset_new_554800/`）は、v1（552,992枚、2022年）ではなく **HaGRID 2.0**（554,800枚、2023年、ブランチ `Hagrid_v2`）。`Hagrid_v2` の README も、v1 と同じライセンス PDF を指す。非商用の制限は、どの README と PDF にも見当たらない
- この回では、手元の評価に HaGRID 2.0 を使った。**#23 でこの判断を取り消した**。2.0 は論文に非商用とあるので使わず、v1 の 384p ミラーに置き換えた（上の「使っているデータとモデルの商用可否」）
- いまの取得は `scripts/fetch_hagrid.sh`。ミラーの zip（約1GB）を丸ごと取り、名前順の先頭 N 枚を展開する。名前は UUID なので、並べて先頭を取るだけで再現できる無作為抽出になる
- 評価と学習の一覧（`data/hagrid_v1/*.txt`）は git に入れてある。2つのスクリプトは互いの一覧を除外に使うので、空の環境で作り直すと作る順で中身が変わる（#74）。一覧があれば `fetch_hagrid.sh` は展開だけを行い、`train_list.py` は同じ一覧を書き直す（`train_list.py call dislike fist four like mute ok one palm peace peace_inverted rock stop stop_inverted three three2 two_up two_up_inverted`。クラスの順と `--per-class 500` が同じときだけ）

## EasyPortrait の学習用の取得（#46）

- 学習用の画像は `scripts/fetch_easyportrait_train.py N` で取る。配布元の v2 の `train.zip`（68.3 GB）を HTTP Range で読み、目次（約4 MB）と名前順の先頭 N 枚だけを取る。正解マスクは手元の `annotations.zip` の `train/` から取る
- `train.zip` の画像は元の解像度（長い辺が約3000 px）で、マスク（長い辺が最大1920 px）より大きい。縦横比が一致することを確かめてから（許す差は1 px か、マスクの高さの丸めで動く幅のうち大きい方。3840×1819 の画像と 1920×909 のマスクで 1.06 px ずれた）、両方を同じ大きさ（既定は長い辺512 px）に縮める
- 20枚で取得は77.1 MB だった。目次の4.0 MB と、20枚の圧縮サイズの和72.2 MB で、ほぼ説明できる。test の id との重なりは無い
- **学習に使うとき、`ep_train` の正解は EasyPortrait の人手のマスクそのもの**（`.cache/train-data/ep_train_teacher_e8zgg4k`、`bench/results/2026-12-01-selfie-ep4k/gt_masks.py` が作る）。`--teacher teacher_hyb*` はこれへの symlink をたどるので、**先生のモデルの出力ではない**。この重みの EasyPortrait の点は「先生がどこまで届くか」としては読めない（#361）
- 1本の接続では1分に約2枚しか取れない。`--workers`（既定16）の数だけ接続を張る。24本で1,000枚（画像 3.39 GB）が約5分だった（#47）
