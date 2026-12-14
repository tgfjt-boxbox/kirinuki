#!/bin/bash
# Assemble the npm package from npm/ into OUT (default _npm/) and run tools/leak_check.py over it.
# usage: scripts/build_npm.sh [OUT]
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-_npm}"
tracked="$(git ls-files -- "$out")"
if [ -n "$tracked" ]; then
  echo "build_npm: $out holds tracked files; choose another OUT" >&2
  exit 1
fi
rm -rf "${out:?}"
mkdir -p "$out"

cp npm/index.js npm/package.json npm/README.md npm/NOTICE npm/kirinuki.tflite npm/kirinuki-video.tflite npm/kirinuki-video.json LICENSE site/LICENSE-Apache-2.0.txt "$out/"

# leak_check reads git trees, so stage OUT into a throwaway bare repository.
git_dir="$(mktemp -d "${TMPDIR:-/tmp}/npm-git.XXXXXX")"
trap 'rm -rf "$git_dir"' EXIT
git init -q --bare "$git_dir"
g() { git --git-dir="$git_dir" --work-tree="$out" "$@"; }
g add -A --force
python3 -I tools/leak_check.py --repo "$git_dir" --head "$(g write-tree)" --all
