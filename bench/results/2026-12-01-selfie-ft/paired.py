import json
import sys
from pathlib import Path
import numpy as np
here = Path(__file__).parent
sys.path.insert(0, str(here.parents[1]))
from compare import clustered_paired_se

def kept(name):
    rows = [json.loads(l) for l in (here / name).read_text().splitlines()]
    return {(r["image"], r["hand"], r["finger"]): r["kept"] for r in rows}

e0, ft = kept("fingers_sg_e0.jsonl"), kept("fingers_sg_ft_e8_s0.jsonl")
assert e0.keys() == ft.keys()
keys = sorted(e0)
cols = {
    "MediaPipe selfie_segmenter": [e0[k]["selfie_segmenter"] for k in keys],
    "torch sg_e0": [e0[k]["litertjs_multiclass"] for k in keys],
    "torch sg_ft_e8_s0 (fp16)": [ft[k]["litertjs_multiclass"] for k in keys],
    "MediaPipe multiclass": [e0[k]["selfie_multiclass_256x256"] for k in keys],
}
print(f"{len(keys)} fingers")
for n, v in cols.items():
    print(f"{n}\t{np.mean(v):.4f}")
for a, b in (("torch sg_ft_e8_s0 (fp16)", "torch sg_e0"), ("torch sg_ft_e8_s0 (fp16)", "MediaPipe multiclass"), ("torch sg_e0", "MediaPipe selfie_segmenter")):
    d = np.array(cols[a], float) - np.array(cols[b], float)
    print(f"{a} - {b}: {d.mean():+.4f} se {clustered_paired_se(keys, d):.4f} gained {(d > 0).sum()} lost {(d < 0).sum()}")
