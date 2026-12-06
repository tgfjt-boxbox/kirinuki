#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-06-skin-near-hands/run-ipn.sh IPN_DIR OUT_DIR [JOBS]
# Runs bench/hand_flicker.py over all of IPN Hand as bench/results/2026-12-06-ipn-all/run.sh does (see its README for
# IPN_DIR), then writes this folder's ipn.md (6fc100 is the new configuration).
set -eu
IPN=$1 OUT=$2 JOBS=${3:-6}; mkdir -p "$OUT"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
here=bench/results/2026-12-06-keep-rule
$py -I bench/results/2026-12-06-ipn-shift/clips.py "$IPN" 16
rm -f "$OUT"/*.part?.json
pids=()
for list in throw point; do
  rm -f "$IPN/$list".part?
  split -l $(( ($(wc -l < "$IPN/$list.txt") + JOBS - 1) / JOBS )) -a 1 "$IPN/$list.txt" "$IPN/$list.part"
  for part in "$IPN/$list".part?; do
    $py bench/hand_flicker.py "$OUT/$(basename "$part").json" --video --truth "$IPN/segment" --list "$part" \
      --limit 100000 --frames 16 --skip 4 > "$OUT/$(basename "$part").log" 2>&1 &
    pids+=($!)
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
$py -I $here/ipn_table.py "$OUT" > $here/ipn.md
