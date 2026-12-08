#!/bin/bash
set -euo pipefail
INBOX=${1:?inbox dir with the green-screen videos}
OUT=${2:?output dir}
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl
.venv/bin/python bench/greenscreen_gt.py "$OUT" --eval hands-near-far,30sec-hands \
  "$INBOX"/hands-shapes.mov "$INBOX"/hands-motion.mov "$INBOX"/hands-near-far.mov \
  "$INBOX"/objects.mov "$INBOX"/hair-posture.mov "$INBOX"/30sec-hands.mov
.venv/bin/python bench/eval_greenscreen.py "$OUT" "$OUT/eval.json"
