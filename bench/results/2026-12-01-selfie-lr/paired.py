import json
import sys
from pathlib import Path
import numpy as np
here = Path(__file__).parent
sys.path.insert(0, str(here.parents[1]))
from compare import clustered_paired_se

def kept(name):
    rows = [json.loads(l) for l in (here / f"fingers_{name}.jsonl").read_text().splitlines()]
    return {(r["image"], r["hand"], r["finger"]): r["kept"] for r in rows}

runs = {n: kept(n) for n in ("sg_e0", "sg_ft_e8_s0", "sg_ft_e8_lr1e4_s0", "sg_ft_e8_lr3e4_s0")}
keys = sorted(runs["sg_e0"])
assert all(r.keys() == runs["sg_e0"].keys() for r in runs.values())
cols = {n: np.array([r[k]["litertjs_multiclass"] for k in keys], float) for n, r in runs.items()}
cols["multiclass"] = np.array([runs["sg_e0"][k]["selfie_multiclass_256x256"] for k in keys], float)
print(f"{len(keys)} fingers")
for n, v in cols.items():
    print(f"{n}\t{v.mean():.4f}")
for a in ("sg_ft_e8_lr1e4_s0", "sg_ft_e8_lr3e4_s0"):
    for b in ("sg_e0", "sg_ft_e8_s0", "multiclass"):
        d = cols[a] - cols[b]
        print(f"{a} - {b}: {d.mean():+.4f} se {clustered_paired_se(keys, d):.4f} gained {(d > 0).sum()} lost {(d < 0).sum()}")
