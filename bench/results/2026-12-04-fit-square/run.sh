#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-04-fit-square/run.sh ORG OUT_DIR [ep]
# ORG is the org root whose .cache/ holds the base masks and the picked hand outlines (bench/results/2026-12-03-hand-zoom).
# Masks go to ORG/.cache/z165, tables to OUT_DIR. `ep` adds all 4,000 EasyPortrait test images (about 10 minutes).
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z165; H=$C/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
lists=peace_300,palm_300,ok_100,one_100,rock_100,two_up_100
ks=6,6f
$py bench/hand_zoom.py hand $C/hand-gt/gt "$Z/hand_{k}/{list}" $ks
for l in ${lists//,/ }; do $py bench/hand_zoom.py hagrid $l "$Z/fingers_{k}/{list}" $ks; done
hand=("base=$H/base/{list}"); fingers=("base=$C/zshape/base/{list}")
for k in ${ks//,/ }; do hand+=("k$k=$Z/hand_$k/{list}"); fingers+=("k$k=$Z/fingers_$k/{list}"); done
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "${hand[@]}" > $OUT/hand_gt.txt
$py bench/finger_paired.py $lists "${fingers[@]}" 2>/dev/null > $OUT/fingers.txt
if [ "${3:-}" = ep ]; then
  ids=data/easyportrait/ids_all.txt
  $py bench/hand_zoom.py ep data/easyportrait $ids "$Z/ep_{k}" 6f
  $py -I bench/ep_tags.py --ids $ids base=$C/zep4k/base k6=$C/z-hand-zoom/ep_k6 k6f=$Z/ep_6f > $OUT/ep.txt
fi
