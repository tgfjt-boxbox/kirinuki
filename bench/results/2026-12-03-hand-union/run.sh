#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-03-hand-union/run.sh ORG OUT_DIR [ep]
# ORG is the org root whose .cache/ holds the base masks, the guided-filter masks of
# bench/results/2026-12-03-guided-filter/run.sh (ORG/.cache/z-guided, radius 16, eps 1e-3) and the picked hand outlines.
# Masks go to ORG/.cache/z-hand-union, tables to OUT_DIR. `ep` adds EasyPortrait head 1,500.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; G=$C/z-guided; Z=$C/z-hand-union; H=$C/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
$py bench/hand_union.py hand $C/hand-gt/gt "$H/base/{list}" "$G/hand_r16_e1e-3/{list}" "$Z/hand_k{k}/{list}" 1.5,3
for l in peace_300 palm_300; do
  $py bench/hand_union.py hagrid $l "$C/zshape/base/{list}" "$G/fingers_r16_e1e-3/{list}" "$Z/fingers_k{k}/{list}" 1.5,3
done
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "base=$H/base/{list}" "max_all=$G/hand_r16_e1e-3_max/{list}" \
  "max_k1.5=$Z/hand_k1.5/{list}" "max_k3=$Z/hand_k3/{list}" > $OUT/hand_gt.txt
$py bench/finger_paired.py peace_300,palm_300 "base=$C/zshape/base/{list}" "max_all=$G/fingers_r16_e1e-3_max/{list}" \
  "max_k1.5=$Z/fingers_k1.5/{list}" "max_k3=$Z/fingers_k3/{list}" 2>/dev/null > $OUT/fingers.txt
if [ "${3:-}" = ep ]; then
  $py bench/hand_union.py ep data/easyportrait data/easyportrait/ids_head1500.txt $C/zbg/gpu $G/ep_r16_e1e-3 "$Z/ep_k{k}" 1.5,3
  $py -I bench/ep_tags.py base=$C/zbg/gpu max_all=$G/ep_r16_e1e-3_max max_k1.5=$Z/ep_k1.5 max_k3=$Z/ep_k3 r16=$G/ep_r16_e1e-3 > $OUT/ep.txt
fi
