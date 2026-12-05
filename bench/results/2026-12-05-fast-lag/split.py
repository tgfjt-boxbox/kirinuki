"""Split the xor px change of the hand zoom into the zoom itself (6f minus base) and the held boxes (6f_every3 minus 6f),
and show how far the held and lagged boxes leave the mask of a fresh box (off_6f, see bench/hand_flicker.py).

usage (from kirinuki/): .venv/bin/python -I bench/results/2026-12-05-fast-lag/split.py OUT_DIR/*.json
"""
import json
import sys
from pathlib import Path

import numpy as np


def paired(rows, name, ref, key="xor_px"):
    d = np.array([r[name][key] - r[ref][key] for r in rows])
    return f"{d.mean():+.0f} ± {d.std(ddof=1) / np.sqrt(len(d)):.0f}"


LAGS = ("6f_every3_lag1", "6f_every3_lag2", "6f_every3_lag4")
print("| clips | base xor px | 6f minus base | 6f_every3 minus 6f | s3fm minus base | 6f_every3 off_6f | "
      + " | ".join(f"{n[10:]} off_6f minus 6f_every3" for n in LAGS) + " |")
print("| --- " * (6 + len(LAGS)) + "|")
for path in sorted(sys.argv[1:], key=lambda p: (Path(p).stem.split("_")[0], int(Path(p).stem.split("step")[1]))):
    data = json.loads(Path(path).read_text())
    rows = data["rows"]
    print(f"| {Path(path).stem} ({len(rows)}) | {data['summary']['base']['xor_px']:.0f} | {paired(rows, '6f', 'base')} | "
          f"{paired(rows, '6f_every3', '6f')} | {paired(rows, 's3fm', 'base')} | "
          f"{data['summary']['6f_every3']['off_6f']:.0f} | "
          + " | ".join(paired(rows, n, "6f_every3", "off_6f") for n in LAGS) + " |")
