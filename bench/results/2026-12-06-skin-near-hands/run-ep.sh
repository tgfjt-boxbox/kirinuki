#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-06-skin-near-hands/run-ep.sh ORG OUT_DIR
# Pastes the second pass of 6f, 6fm and s3fmh onto the browser's one-pass mask (ORG/.cache/zep4k/base) for the 4,000
# EasyPortrait images, as bench/results/2026-12-04-skin-browser-first does for s3fm (whose masks it reads from
# ORG/.cache/z176/ep_bs3fm). Masks go to ORG/.cache/z194, the table to OUT_DIR/ep.txt.
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z194
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
ids=data/easyportrait/ids_all.txt
$py bench/hand_zoom.py ep data/easyportrait $ids "$Z/ep_b{k}" 6f,6fm,s3fmh --first $C/zep4k/base
$py -I bench/ep_tags.py --ids $ids --json $Z/ep.json base=$C/zep4k/base bs3fm=$C/z176/ep_bs3fm b6f=$Z/ep_b6f \
  b6fm=$Z/ep_b6fm bs3fmh=$Z/ep_bs3fmh > $OUT/ep.txt
