#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-03-hand-zoom/run.sh ORG OUT_DIR [ep]
# ORG is the org root whose .cache/ holds the base masks and the picked hand outlines (see README.md). Hand-zoom masks
# go to ORG/.cache/z-hand-zoom, tables to OUT_DIR. `ep` adds all 4,000 EasyPortrait test images and the subset where a hand changed the mask.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z-hand-zoom; H=$C/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
$py bench/hand_zoom.py hand $C/hand-gt/gt "$Z/hand_k{k}/{list}" 0,3,4,5,6,8
for l in peace_300 palm_300; do $py bench/hand_zoom.py hagrid $l "$Z/fingers_k{k}/{list}" 0,5,6; done
hand=("base=$H/base/{list}" "mc_zoom=$H/mc_zoom/{list}"); fingers=("base=$C/zshape/base/{list}" "mc_zoom=$C/zshape/basezoom/{list}")
for k in 0 3 4 5 6 8; do hand+=("k$k=$Z/hand_k$k/{list}"); done
for k in 0 5 6; do fingers+=("k$k=$Z/fingers_k$k/{list}"); done
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "${hand[@]}" > $OUT/hand_gt.txt
$py bench/finger_paired.py peace_300,palm_300 "${fingers[@]}" 2>/dev/null > $OUT/fingers.txt
if [ "${3:-}" = ep ]; then
  ids=data/easyportrait/ids_all.txt
  $py bench/hand_zoom.py ep data/easyportrait $ids "$Z/ep_k{k}" 0,5,6
  $py -I bench/results/2026-12-03-hand-zoom/changed.py $ids $Z/ep_k0 $Z/ep_k5 $OUT/ep_hand_ids.txt
  ep=(base=$C/zep4k/base k0=$Z/ep_k0 k5=$Z/ep_k5 k6=$Z/ep_k6)
  $py -I bench/ep_tags.py --ids $ids "${ep[@]}" > $OUT/ep.txt
  $py -I bench/ep_tags.py --ids $OUT/ep_hand_ids.txt "${ep[@]}" > $OUT/ep_hand.txt
  $py -I bench/ep_tags.py --ids $OUT/ep_hand_ids.txt "${ep[@]:1}" > $OUT/ep_hand_vs_k0.txt
fi
