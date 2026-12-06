#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-06-ipn-all/run.sh IPN_DIR OUT_DIR [JOBS]
# IPN_DIR holds Annot_List.txt, metadata.csv, videos/ and segment/ of all of IPN Hand (see README.md). Splits each clip
# list into JOBS parts (default 6), runs bench/hand_flicker.py on them in parallel, and writes the tables to this folder.
set -eu
IPN=$1 OUT=$2 JOBS=${3:-6}; mkdir -p "$OUT"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
here=bench/results/2026-12-06-ipn-all
$py -I bench/results/2026-12-06-ipn-shift/clips.py "$IPN" 16
rm -f "$OUT"/*.part?.json
pids=()
for list in throw point; do
  rm -f "$IPN/$list".part?
  split -l $(( ($(wc -l < "$IPN/$list.txt") + JOBS - 1) / JOBS )) -a 1 "$IPN/$list.txt" "$IPN/$list.part"
  for part in "$IPN/$list".part?; do
    $py bench/hand_flicker.py "$OUT/$(basename "$part").json" --video --truth "$IPN/segment" --list "$part" \
      --limit 100000 --frames 16 --skip 4 --lags 1,2 > "$OUT/$(basename "$part").log" 2>&1 &
    pids+=($!)
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
$py -I $here/table.py "$IPN/metadata.csv" "$OUT" > $here/table.md
