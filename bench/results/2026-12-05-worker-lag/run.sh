#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-05-worker-lag/run.sh OUT_DIR
# Writes the per-clip JSON of bench/hand_flicker.py to OUT_DIR and the summary table to this folder. About 15 minutes.
set -eu
OUT=$1; mkdir -p "$OUT"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
peace=data/hagrid_v1/peace_300.txt palm=data/hagrid_v1/palm_300.txt
$py bench/hand_flicker.py "$OUT/peace_step2.json" --list $peace --limit 300 --step 2 --frames 16 --scale 1.25 --skip 4 --lags 1,2,4 > /dev/null &
$py bench/hand_flicker.py "$OUT/peace_step4.json" --list $peace --limit 300 --step 4 --frames 16 --scale 1.25 --skip 4 --lags 1,2,4 > /dev/null &
$py bench/hand_flicker.py "$OUT/peace_step8.json" --list $peace --limit 300 --step 8 --frames 16 --scale 1.25 --skip 4 --lags 1,2,4 > /dev/null &
$py bench/hand_flicker.py "$OUT/palm_step8.json" --list $palm --limit 300 --step 8 --frames 16 --scale 1.25 --skip 4 --lags 1,2,4 > /dev/null &
wait
$py -I bench/results/2026-12-05-worker-lag/table.py "$OUT"/p*.json > bench/results/2026-12-05-worker-lag/table.md
