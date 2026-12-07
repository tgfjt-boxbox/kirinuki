#!/bin/bash
# Assemble the GitHub Pages site for demo/ into OUT (default _site/) and run tools/leak_check.py over it.
# Run scripts/fetch_models.sh, fetch_litertjs.sh and fetch_tasks_vision.sh first.
# The demo loads ../bench/browser/… and ../models/…, so OUT keeps the repository's layout for those paths.
# usage: scripts/build_site.sh [OUT]
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-_site}"
rm -rf "${out:?}"
mkdir -p "$out/bench/browser/vendor/litertjs" "$out/models"

cp -R demo "$out/"
cp bench/browser/litert_core.js bench/browser/litert_gpu.js bench/browser/compositor.js "$out/bench/browser/"
cp -R bench/browser/vendor/litertjs/core bench/browser/vendor/litertjs/wasm-utils "$out/bench/browser/vendor/litertjs/"
cp -R bench/browser/vendor/package "$out/bench/browser/vendor/"
cp models/selfie_multiclass_256x256.tflite models/hand_landmarker.task "$out/models/"
cp site/index.html site/NOTICE site/LICENSE-Apache-2.0.txt "$out/"

# leak_check reads git trees, so stage OUT into a throwaway bare repository and add the allow list only to its tree.
git_dir="$(mktemp -d "${TMPDIR:-/tmp}/site-git.XXXXXX")"
trap 'rm -rf "$git_dir"' EXIT
git init -q --bare "$git_dir"
g() { git --git-dir="$git_dir" --work-tree="$out" "$@"; }
g add -A --force
g update-index --add --cacheinfo "100644,$(g hash-object -w site/leak-allow),.leak-allow"
python3 -I tools/leak_check.py --repo "$git_dir" --head "$(g write-tree)" --all
