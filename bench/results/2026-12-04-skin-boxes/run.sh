#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-04-skin-boxes/run.sh ORG OUT_DIR [ep]
# ORG is the org root whose .cache/ holds the base masks and the picked hand outlines (bench/results/2026-12-03-hand-zoom).
# Masks go to ORG/.cache/z161, tables to OUT_DIR. `ep` adds all 4,000 EasyPortrait test images (about 10 minutes).
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z161; H=$C/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
lists=peace_300,palm_300,ok_100,one_100,rock_100,two_up_100
$py bench/hand_zoom.py hand $C/hand-gt/gt "$Z/hand_{k}/{list}" 6,s3
for l in ${lists//,/ }; do $py bench/hand_zoom.py hagrid $l "$Z/fingers_{k}/{list}" 6,s3; done
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "base=$H/base/{list}" "k6=$Z/hand_6/{list}" "s3=$Z/hand_s3/{list}" > $OUT/hand_gt.txt
$py bench/finger_paired.py $lists "base=$C/zshape/base/{list}" "k6=$Z/fingers_6/{list}" "s3=$Z/fingers_s3/{list}" 2>/dev/null > $OUT/fingers.txt
if [ "${3:-}" = ep ]; then
  ids=data/easyportrait/ids_all.txt
  $py bench/hand_zoom.py ep data/easyportrait $ids "$Z/ep_{k}" s3
  $py -I bench/ep_tags.py --ids $ids base=$C/zep4k/base k0=$C/z-hand-zoom/ep_k0 k6=$C/z-hand-zoom/ep_k6 s3=$Z/ep_s3 > $OUT/ep.txt
fi
