#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-04-skin-keep/run.sh ORG OUT_DIR [ep]
# ORG is the org root whose .cache/ holds the base masks, the picked hand outlines, the K=6f masks (z165) and s3 (z161).
# Masks go to ORG/.cache/z161b, tables to OUT_DIR. `ep` adds all 4,000 EasyPortrait test images (about 10 minutes).
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z161b; H=$C/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
ks=s3,s3f,s3m,s3fm
lists=peace_300,palm_300,ok_100,one_100,rock_100,two_up_100
$py bench/hand_zoom.py hand $C/hand-gt/gt "$Z/hand_{k}/{list}" $ks
for l in ${lists//,/ }; do $py bench/hand_zoom.py hagrid $l "$Z/fingers_{k}/{list}" $ks; done
gt=(); fingers=(); for k in ${ks//,/ }; do gt+=("$k=$Z/hand_$k/{list}"); fingers+=("$k=$Z/fingers_$k/{list}"); done
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "base=$H/base/{list}" "k6f=$C/z165/hand_6f/{list}" "${gt[@]}" > $OUT/hand_gt.txt
$py bench/finger_paired.py $lists "base=$C/zshape/base/{list}" "k6f=$C/z165/fingers_6f/{list}" "${fingers[@]}" 2>/dev/null > $OUT/fingers.txt
if [ "${3:-}" = ep ]; then
  ids=data/easyportrait/ids_all.txt
  $py bench/hand_zoom.py ep data/easyportrait $ids "$Z/ep_{k}" s3f,s3m,s3fm
  $py -I bench/ep_tags.py --ids $ids base=$C/zep4k/base k6f=$C/z165/ep_6f s3=$C/z161/ep_s3 s3f=$Z/ep_s3f s3m=$Z/ep_s3m s3fm=$Z/ep_s3fm > $OUT/ep.txt
fi
