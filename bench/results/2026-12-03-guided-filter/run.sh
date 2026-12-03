#!/bin/bash
# usage (from kirinuki/): bench/results/2026-12-03-guided-filter/run.sh ORG OUT_DIR [ep]
# ORG is the org root whose .cache/ holds the masks and the picked hand outlines (see README.md). Refined masks go
# to ORG/.cache/z-guided, tables to OUT_DIR. `ep` adds EasyPortrait head 1,500 (about 10 minutes per radius).
set -eu
ORG=$1; OUT=$2; mkdir -p "$OUT"; C=$ORG/.cache; Z=$C/z-guided; H=$C/hand-gt/masks
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl PYTHONPATH=bench
py=.venv/bin/python
union() { $py -I bench/results/2026-12-03-guided-filter/union.py "$@"; }
hand=("base=$H/base/{list}"); fingers=("base=$C/zshape/base/{list}"); ep=("base=$C/zbg/gpu")
for r in 2 4 8 16; do for e in 1e-4 1e-3; do
  $py bench/refine_guided.py hand $C/hand-gt/gt "$H/base/{list}" "$Z/hand_r${r}_e$e/{list}" $r $e
  for l in peace_300 palm_300; do
    $py bench/refine_guided.py hagrid $l $C/zshape/base/$l $Z/fingers_r${r}_e$e/$l $r $e
  done
  hand+=("r${r}_e$e=$Z/hand_r${r}_e$e/{list}"); fingers+=("r${r}_e$e=$Z/fingers_r${r}_e$e/{list}")
done; done
for r in 8 16; do
  union $H/base $Z/hand_r${r}_e1e-3 $Z/hand_r${r}_e1e-3_max
  union $C/zshape/base $Z/fingers_r${r}_e1e-3 $Z/fingers_r${r}_e1e-3_max
  hand+=("r${r}_e1e-3_max=$Z/hand_r${r}_e1e-3_max/{list}"); fingers+=("r${r}_e1e-3_max=$Z/fingers_r${r}_e1e-3_max/{list}")
done
for src in mc_zoom e8_zoom; do
  $py bench/refine_guided.py hand $C/hand-gt/gt "$H/$src/{list}" "$Z/hand_${src}_r16_e1e-3/{list}" 16 1e-3
  hand+=("$src=$H/$src/{list}" "${src}_r16_e1e-3=$Z/hand_${src}_r16_e1e-3/{list}")
done
$py bench/eval_hand_gt.py $C/hand-gt/gt $OUT/hand_gt.json "${hand[@]}" > $OUT/hand_gt.txt
$py bench/finger_paired.py peace_300,palm_300 "${fingers[@]}" 2>/dev/null > $OUT/fingers.txt
if [ "${3:-}" = ep ]; then
  for r in 8 16; do
    $py bench/refine_guided.py ep data/easyportrait data/easyportrait/ids_head1500.txt $C/zbg/gpu $Z/ep_r${r}_e1e-3 $r 1e-3
    union $C/zbg/gpu $Z/ep_r${r}_e1e-3 $Z/ep_r${r}_e1e-3_max --flat
    ep+=("r${r}_e1e-3=$Z/ep_r${r}_e1e-3" "r${r}_e1e-3_max=$Z/ep_r${r}_e1e-3_max")
  done
  $py -I bench/ep_tags.py --json $OUT/ep.json "${ep[@]}" > $OUT/ep.txt
fi
