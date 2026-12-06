#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-06-keep-rule/run.sh ORG OUT_DIR [ep]
# Applies the keep rules of bench/hand_keep.py to the one-pass and 6f masks that
# bench/results/2026-12-06-skin-near-hands/run-hand.sh and run-ep.sh wrote to ORG/.cache/z194, and scores them on the
# picked hand outlines, the finger cores of peace_300 and palm_300 and, with ep, the 4,000 EasyPortrait images.
# Masks go to ORG/.cache/z198, tables to OUT_DIR.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z194; Y=$C/z198
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
rules=(m f60 f70 f80 z30 c25 c50 c100 c200 c400)
$py bench/hand_keep.py "$Z/hand_0/{list}" "$Z/hand_6f/{list}" "$Y/hand_{rule}/{list}" "$(IFS=,; echo "${rules[*]}")"
$py bench/hand_keep.py "$Z/fingers_0/{list}" "$Z/fingers_6f/{list}" "$Y/fingers_{rule}/{list}" "$(IFS=,; echo "${rules[*]}")"
hand=("base=$C/hand-gt/masks/base/{list}" "k6f=$Z/hand_6f/{list}"); fingers=("k6fm=$Z/fingers_6fm/{list}" "k6f=$Z/fingers_6f/{list}")
for r in "${rules[@]}"; do hand+=("$r=$Y/hand_$r/{list}"); fingers+=("$r=$Y/fingers_$r/{list}"); done
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "${hand[@]}" > $OUT/hand_gt.txt
$py bench/finger_paired.py peace_300,palm_300 "${fingers[@]}" 2>/dev/null > $OUT/fingers.txt
$py bench/results/2026-12-06-keep-rule/paired.py $OUT/hand_gt.json m > $OUT/hand_gt_vs_m.txt
if [ "${3:-}" = ep ]; then
  $py bench/hand_keep.py $C/zep4k/base $Z/ep_b6f "$Y/ep_{rule}" m,c50,c100
  $py -I bench/ep_tags.py --ids data/easyportrait/ids_all.txt --json $Y/ep.json base=$C/zep4k/base b6f=$Z/ep_b6f \
    b6fm=$Z/ep_b6fm m=$Y/ep_m c50=$Y/ep_c50 c100=$Y/ep_c100 > $OUT/ep.txt
fi
