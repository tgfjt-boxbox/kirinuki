#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-06-skin-near-hands/run-hand.sh ORG OUT_DIR
# Scores 6f, 6fm and s3fmh on the picked hand outlines and the finger cores of peace_300 and palm_300, as
# bench/results/2026-12-03-hand-zoom does. Masks go to ORG/.cache/z194, tables to OUT_DIR.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z194; H=$C/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
ks=(0 6f 6fm s3fm s3fmh)
$py bench/hand_zoom.py hand $C/hand-gt/gt "$Z/hand_{k}/{list}" "$(IFS=,; echo "${ks[*]}")"
for l in peace_300 palm_300; do $py bench/hand_zoom.py hagrid $l "$Z/fingers_{k}/{list}" "$(IFS=,; echo "${ks[*]}")"; done
hand=("base=$H/base/{list}"); fingers=("base=$C/zshape/base/{list}")
for k in "${ks[@]}"; do hand+=("k$k=$Z/hand_$k/{list}"); fingers+=("k$k=$Z/fingers_$k/{list}"); done
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "${hand[@]}" > $OUT/hand_gt.txt
$py bench/finger_paired.py peace_300,palm_300 "${fingers[@]}" 2>/dev/null > $OUT/fingers.txt
