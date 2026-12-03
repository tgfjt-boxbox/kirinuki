#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-03-student-e16/run.sh ORG OUT_DIR
# ORG is the org root that holds .cache/ with the masks (see README.md); the tables go to OUT_DIR.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; M=$ORG/.cache/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
for s in 0 1; do
  .venv/bin/python bench/eval_hand_gt.py $ORG/.cache/hand-gt/gt $OUT/hand_gt_s$s.json \
    e8_s$s=$M/student_e8z_s$s/{list} e16_s$s=$M/student_e16_s$s/{list} base=$M/base/{list} > $OUT/hand_gt_s$s.txt
  for l in peace palm; do
    .venv/bin/python bench/finger_paired.py ${l}_300 e8_s$s=$ORG/.cache/z147/${l}_s$s e16_s$s=$ORG/.cache/z151/${l}_s$s 2>/dev/null > $OUT/fingers_${l}_s$s.txt
  done
done
