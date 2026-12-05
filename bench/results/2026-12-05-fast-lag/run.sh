#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-05-fast-lag/run.sh OUT_DIR
# Writes the per-clip JSON of bench/hand_flicker.py to OUT_DIR and the summary table to this folder.
set -eu
OUT=$1; mkdir -p "$OUT"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
for list in peace palm; do
  for step in 8 16 32; do
    $py bench/hand_flicker.py "$OUT/${list}_step$step.json" --list data/hagrid_v1/${list}_300.txt --limit 300 \
      --step $step --frames 10 --scale 1.6 --skip 4 --lags 1,2,4 > /dev/null &
  done
done
wait
$py -I bench/results/2026-12-05-worker-lag/table.py "$OUT"/p*.json > bench/results/2026-12-05-fast-lag/table.md
$py -I bench/results/2026-12-05-fast-lag/split.py "$OUT"/p*.json > bench/results/2026-12-05-fast-lag/split.md
