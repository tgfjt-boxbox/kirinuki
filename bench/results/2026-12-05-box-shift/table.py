"""Paired off_6f and xor_px of the shifted boxes (#186) against the held ones, per lag, from bench/hand_flicker.py JSON."""
import json
import sys
from pathlib import Path

import numpy as np


def paired(rows, a, b, key):
    d = np.array([r[a][key] - r[b][key] for r in rows])
    return f"{d.mean():+.0f} ± {d.std(ddof=1) / np.sqrt(len(d)):.0f}"


print("off_6f and xor_px are pixels per scored frame; ± is the SE of the paired difference over clips.\n")
print("| run | lag | off_6f held − 6f_every3 | off_6f shift − 6f_every3 | off_6f shift − held | xor_px shift − held |")
print("| --- | --- | --- | --- | --- | --- |")
for path in sys.argv[1:]:
    rows = json.loads(Path(path).read_text())["rows"]
    for lag in (0, 1, 2):
        held = f"6f_every3_lag{lag}" if lag else "6f_every3"
        shift = f"{held}_shift"
        print(f"| {Path(path).stem} ({len(rows)}) | {lag} | {paired(rows, held, '6f_every3', 'off_6f')} | "
              f"{paired(rows, shift, '6f_every3', 'off_6f')} | {paired(rows, shift, held, 'off_6f')} | "
              f"{paired(rows, shift, held, 'xor_px')} |")
