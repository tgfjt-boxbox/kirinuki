"""How fast the hand moves in the clips of clips.py: per clip, the median step of the first hand's centre.

usage (from kirinuki/): PYTHONPATH=bench .venv/bin/python bench/results/2026-12-06-ipn-shift/speed.py IPN_DIR
"""
import sys
from types import SimpleNamespace

import numpy as np

from hand_flicker import filmed, hands
from hand_zoom import landmarker

for name in ("throw", "point"):
    args = SimpleNamespace(list=f"{sys.argv[1]}/{name}.txt", limit=300, frames=16)
    detector = landmarker()
    speeds, nohand = [], 0
    for line, frames, _ in filmed(args):
        found = [hands(detector, f) for f in frames]
        cs = [(h[0][0] + h[0][1]) / 2 if h else None for h in found]
        steps = [np.hypot(*(b - a)) for a, b in zip(cs, cs[1:]) if a is not None and b is not None]
        if steps:
            speeds.append(np.median(steps))
        else:
            nohand += 1
    p25, p50, p75 = np.percentile(speeds, [25, 50, 75])
    print(f"{name}: {len(speeds) + nohand} clips, {nohand} without a hand pair, "
          f"median px/frame p25 {p25:.1f} p50 {p50:.1f} p75 {p75:.1f}")
