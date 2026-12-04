#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-04-skin-browser-first/run.sh ORG OUT_DIR
# ORG is the org root whose .cache/ holds the browser masks (zep4k/base) and the Python-pass masks of
# bench/results/2026-12-04-skin-keep (z-hand-zoom/ep_k0, z161b/ep_s3fm). Masks go to ORG/.cache/z176, tables to OUT_DIR.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z176
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
ids=data/easyportrait/ids_all.txt
$py bench/hand_zoom.py ep data/easyportrait $ids "$Z/ep_b{k}" 0,s3fm --first $C/zep4k/base
$py -I bench/ep_tags.py --ids $ids --json $Z/ep.json base=$C/zep4k/base b0=$Z/ep_b0 bs3fm=$Z/ep_bs3fm k0=$C/z-hand-zoom/ep_k0 s3fm=$C/z161b/ep_s3fm > $OUT/ep.txt
