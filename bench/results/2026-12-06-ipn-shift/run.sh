#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-06-ipn-shift/run.sh IPN_DIR OUT_DIR
# IPN_DIR holds IPN Hand's Annot_List.txt and the extracted videos/ (see README.md). Writes the per-clip JSON of
# bench/hand_flicker.py to OUT_DIR and the summary table to this folder.
set -eu
IPN=$1 OUT=$2; mkdir -p "$OUT"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
here=bench/results/2026-12-06-ipn-shift
$py -I $here/clips.py "$IPN" 16
for list in throw point; do
  $py bench/hand_flicker.py "$OUT/$list.json" --video --list "$IPN/$list.txt" --limit 300 \
    --frames 16 --skip 4 --lags 1,2 > /dev/null 2>&1 &
done
wait
$py -I bench/results/2026-12-05-box-shift/table.py "$OUT"/throw.json "$OUT"/point.json > $here/table.md
