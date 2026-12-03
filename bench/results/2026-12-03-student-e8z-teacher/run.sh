#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-03-student-e8z-teacher/run.sh ORG OUT_DIR
# ORG is the org root that holds .cache/ with the masks (see README.md); the tables go to OUT_DIR.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; M=$ORG/.cache/hand-gt/masks; Z=$ORG/.cache/z147
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
for s in 0 1 2; do
  .venv/bin/python bench/eval_hand_gt.py $ORG/.cache/hand-gt/gt $OUT/hand_gt_s$s.json \
    old_s$s=$M/student_hard_s$s/{list} new_s$s=$M/student_e8z_s$s/{list} > $OUT/hand_gt_s$s.txt
  for l in peace palm; do
    .venv/bin/python bench/finger_paired.py ${l}_300 old_s$s=$ORG/.cache/z134/${l}_s$s new_s$s=$Z/${l}_s$s 2>/dev/null > $OUT/fingers_${l}_s$s.txt
  done
done
.venv/bin/python bench/eval_hand_gt.py $ORG/.cache/hand-gt/gt $OUT/hand_gt_vs_base.json base=$M/base/{list} \
  $(for s in 0 1 2; do echo old_s$s=$M/student_hard_s$s/{list} new_s$s=$M/student_e8z_s$s/{list}; done) > $OUT/hand_gt_vs_base.txt
.venv/bin/python -I bench/ep_tags.py --json $OUT/ep.json old_s0=$ORG/.cache/z132/st_gpu \
  new_s0=$Z/ep_s0 new_s1=$Z/ep_s1 new_s2=$Z/ep_s2 mc=$ORG/.cache/z132/mc_gpu > $OUT/ep.txt
