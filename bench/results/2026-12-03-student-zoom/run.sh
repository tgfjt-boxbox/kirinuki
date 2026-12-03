#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-03-student-zoom/run.sh ORG OUT_DIR
# ORG is the org root that holds .cache/ with the masks (see README.md); the tables go to OUT_DIR.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; M=$ORG/.cache/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
for s in 0 1 2; do
  .venv/bin/python bench/eval_hand_gt.py $ORG/.cache/hand-gt/gt $OUT/hand_gt_s$s.json \
    gpu_s$s=$M/student_e8z_s$s/{list} zoom_s$s=$M/student_e8z_s${s}_zoom/{list} base=$M/base/{list} mc_zoom=$M/mc_zoom/{list} > $OUT/hand_gt_s$s.txt
  for l in peace palm; do
    .venv/bin/python bench/finger_paired.py ${l}_300 gpu_s$s=$ORG/.cache/z147/${l}_s$s zoom_s$s=$ORG/.cache/z149/${l}_s$s 2>/dev/null > $OUT/fingers_${l}_s$s.txt
  done
done
