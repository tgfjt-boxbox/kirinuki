#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-04-browser-hand-masks/score.sh ORG OUT_DIR [ep]
# Scores the browser hand-zoom masks in ORG/.cache/z158d/hand/{peace_300,palm_300,ep} (README.md says how to write them)
# against the one-pass masks and the Python 6f masks of bench/results/2026-12-04-fit-square.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; B=$C/z158d/hand
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "base=$C/hand-gt/masks/base/{list}" "py6f=$C/z165/hand_6f/{list}" "browser=$B/{list}" > $OUT/hand_gt.txt
$py bench/finger_paired.py peace_300,palm_300 "base=$C/zshape/base/{list}" "py6f=$C/z165/fingers_6f/{list}" "browser=$B/{list}" 2>/dev/null > $OUT/fingers.txt
if [ "${3:-}" = ep ]; then
  $py -I bench/ep_tags.py --ids data/easyportrait/ids_all.txt base=$C/zep4k/base py6f=$C/z165/ep_6f browser=$B/ep > $OUT/ep.txt
fi
