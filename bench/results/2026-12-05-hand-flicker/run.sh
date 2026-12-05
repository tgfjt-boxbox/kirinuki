#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-05-hand-flicker/run.sh OUT_DIR
# Writes the per-clip JSON of bench/hand_flicker.py to OUT_DIR and the summary table to this folder.
set -eu
OUT=$1; mkdir -p "$OUT"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
$py bench/hand_flicker.py "$OUT/static.json" --limit 10 --frames 6 --step 0 > /dev/null
$py bench/hand_flicker.py "$OUT/peace_step2.json" --limit 300 --step 2 > /dev/null
$py bench/hand_flicker.py "$OUT/peace_step4.json" --limit 300 --step 4 > /dev/null
$py bench/hand_flicker.py "$OUT/palm_step2.json" --list data/hagrid_v1/palm_300.txt --limit 300 --step 2 > /dev/null
$py -I bench/results/2026-12-05-hand-flicker/table.py "$OUT"/p*.json > bench/results/2026-12-05-hand-flicker/table.md
