#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-06-browser-hand-max/score.sh ORG OUT_DIR
# Scores the browser hand-zoom masks with the max inside the squares (ORG/.cache/z196/hand/{peace_300,palm_300,ep}, written
# as bench/results/2026-12-04-browser-hand-masks/README.md says, with z196 for z158d) against the masks before it (z158d).
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "base=$C/hand-gt/masks/base/{list}" "browser6f=$C/z158d/hand/{list}" "browser6fm=$C/z196/hand/{list}" > $OUT/hand_gt.txt
$py bench/finger_paired.py peace_300,palm_300 "base=$C/zshape/base/{list}" "browser6f=$C/z158d/hand/{list}" "browser6fm=$C/z196/hand/{list}" 2>/dev/null > $OUT/fingers.txt
$py -I bench/ep_tags.py --ids data/easyportrait/ids_all.txt base=$C/zep4k/base browser6f=$C/z158d/hand/ep browser6fm=$C/z196/hand/ep > $OUT/ep.txt
