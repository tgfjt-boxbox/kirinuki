#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-06-ipn-recall/run.sh IPN_DIR OUT_DIR
# IPN_DIR holds what bench/results/2026-12-06-ipn-shift/run.sh needs, plus IPN Hand's segment/ for the same videos.
# Writes the per-clip JSON of bench/hand_flicker.py to OUT_DIR and the summary table to this folder.
set -eu
IPN=$1 OUT=$2; mkdir -p "$OUT"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
here=bench/results/2026-12-06-ipn-recall
$py -I bench/results/2026-12-06-ipn-shift/clips.py "$IPN" 16
for list in throw point; do
  $py bench/hand_flicker.py "$OUT/$list.json" --video --truth "$IPN/segment" --list "$IPN/$list.txt" --limit 300 \
    --frames 16 --skip 4 --lags 1 > /dev/null 2>&1 &
done
wait
$py -I $here/table.py "$OUT"/throw.json "$OUT"/point.json > $here/table.md
