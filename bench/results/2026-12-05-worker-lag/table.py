import json
import sys
from pathlib import Path

import numpy as np


def paired(rows, name, ref, key):
    d = np.array([r[name][key] - r[ref][key] for r in rows])
    return f"{d.mean():+.{5 if key == 'flicker' else 0}f} ± {d.std(ddof=1) / np.sqrt(len(d)):.{5 if key == 'flicker' else 0}f}"


print("| clips | config | flicker | xor px | xor px minus base | flicker minus 6f_every3 | xor px minus 6f_every3 |")
print("| --- | --- | --- | --- | --- | --- | --- |")
for path in sys.argv[1:]:
    data = json.loads(Path(path).read_text())
    s, rows = data["summary"], data["rows"]
    names = ["base", "6f_every3"] + sorted(k for k in s if k.startswith("6f_every3_lag"))
    for name in names:
        c = s[name]
        vs_base = paired(rows, name, "base", "xor_px") if name != "base" else ""
        vs_ref = [paired(rows, name, "6f_every3", k) for k in ("flicker", "xor_px")] if "lag" in name else ["", ""]
        print(f"| {Path(path).stem} ({s['clips']}) | {name} | {c['flicker']:.5f} | {c['xor_px']:.0f} | {vs_base} | "
              f"{vs_ref[0]} | {vs_ref[1]} |")
