import json
from pathlib import Path
import numpy as np
here = Path(__file__).parent
for s in (1, 4):
    mc = json.loads((here / f"mc_s{s}_e0.3.json").read_text())["rows"]
    ft = json.loads((here / f"e8zgg_s0_s{s}_e0.3.json").read_text())["rows"]
    assert [r["image"] for r in mc] == [r["image"] for r in ft]
    for a, b in (("whole", "whole"), ("zoom", "zoom"), ("whole", "zoom"), ("whole_max", "whole_max"), ("zoom_max", "zoom_max")):
        d = np.array([y[b] for y in ft]) - np.array([x[a] for x in mc])
        print(f"step {s}  e8zgg_s0 {b} - multiclass {a}: {d.mean():+.5f} se {d.std(ddof=1) / np.sqrt(len(d)):.5f}  worse clips {(d > 0).sum()}/{len(d)}")
