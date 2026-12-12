#!/bin/bash
# usage: bench/results/2026-12-12-still-flicker/run.sh  (from kirinuki/; writes data/gsl300, then prints the browser step)
set -euo pipefail
here=$(dirname "$0")
mkdir -p data/gsl300_src
while read -r name sha url; do
  f=data/gsl300_src/$name.webm
  [ -f "$f" ] || curl -sfL -A kirinuki-bench -o "$f" "$url"
  echo "$sha  $f" | shasum -a 256 -c -
done < "$here/sources.tsv"
args=()
while read -r name _; do args+=(--clip "$name=data/gsl300_src/$name.webm"); done < "$here/sources.tsv"
.venv/bin/python bench/eval_flicker.py video data/gsl300 "${args[@]}" --frames 300
cat <<'M'
for each NAME in selfie_segmenter selfie_multiclass_256x256 hyb3bw4_384_s3:
  python3 bench/browser/serve_latency.py OUT/NAME.json --mask-dir OUT/NAME --port 8765 &
  agent/chrome-headless --dump-dom 'http://localhost:8765/bench/browser/greenscreen_masks.html#gsl300/NAME/GPU'
.venv/bin/python bench/eval_flicker.py score data/gsl300 gsl300.json --masks selfie_segmenter=OUT/selfie_segmenter \
  --masks selfie_multiclass_256x256=OUT/selfie_multiclass_256x256 --masks kirinuki=OUT/hyb3bw4_384_s3 --ref selfie_segmenter
M
