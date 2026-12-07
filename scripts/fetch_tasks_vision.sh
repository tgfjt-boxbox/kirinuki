#!/bin/bash
# Download @mediapipe/tasks-vision (Apache-2.0) into bench/browser/vendor/package/ and verify the npm integrity hash.
set -euo pipefail
cd "$(dirname "$0")/.."
vendor=bench/browser/vendor
dest="$vendor/package"
version=0.10.22-rc.20250304
integrity=sha512-dElxVXMFGthshfIj+qAVm8KE2jmNo2p8oXFib8WzEjb7GNaX/ClWBc8UJfoSZwjEMVrdHJ4YUfa7P3ifl6MIWw==
mkdir -p "$vendor"

tgz="$vendor/tasks-vision-$version.tgz"
[ -f "$tgz" ] || curl -fsSL -o "$tgz" "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-$version.tgz"
got="sha512-$(openssl dgst -sha512 -binary "$tgz" | openssl base64 -A)"
[ "$got" = "$integrity" ] || { echo "integrity mismatch: $tgz" >&2; exit 1; }
rm -rf "${dest:?}"
mkdir -p "$dest"
tar xzf "$tgz" -C "$dest" --strip-components 1
echo "ok  tasks-vision $version"
