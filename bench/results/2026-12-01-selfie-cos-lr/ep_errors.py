"""EP head-1500 errors of the cosine selfie students at peak lr 3e-4 and 1e-3, seed by seed (#108).

usage (from kirinuki/): .venv/bin/python -I bench/results/2026-12-01-selfie-cos-lr/ep_errors.py SEED...
Reads ../.cache/zsg/ep_sg_ft_e8_{cos,cos1e3}_ep4k_s<SEED>_f16/<id>.png and prints each mask set's FP, FN and mean
image IoU, then lr 1e-3 minus lr 3e-4 per seed with its standard error over images.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
C = Path("../.cache"); R = Path("data/easyportrait")
ids = (R / "ids_head1500.txt").read_text().split()
seeds = sys.argv[1:]
S = {f"{k}_s{s}": f"ep_sg_ft_e8_{v}_ep4k_s{s}_f16" for s in seeds for k, v in (("lr3e4", "cos"), ("lr1e3", "cos1e3"))}
fp = {k: [] for k in S}; fn = {k: [] for k in S}; io = {k: [] for k in S}
for i in ids:
    gt = np.array(Image.open(R/"test"/f"{i}.png")) > 0
    for k, d in S.items():
        p = np.asarray(Image.open(C/"zsg"/d/f"{i}.png").convert("L").resize(gt.shape[::-1], Image.BILINEAR)) / 255.0 >= 0.5
        io[k].append((p & gt).sum() / (p | gt).sum()); fp[k].append((p & ~gt).sum() / gt.size); fn[k].append((~p & gt).sum() / gt.size)
print(f"{len(ids)} images")
for k in S:
    print(f"{k}\tFP {np.mean(fp[k])*100:.3f}%\tFN {np.mean(fn[k])*100:.3f}%\tmean image IoU {np.mean(io[k]):.5f}")
for s in seeds:
    a, b = f"lr1e3_s{s}", f"lr3e4_s{s}"
    for m, v, k in (("IoU", io, 1), ("FN", fn, 100), ("FP", fp, 100)):
        d = np.array(v[a]) - np.array(v[b])
        print(f"{a} - {b}: {m} {d.mean()*k:+.5f} se {d.std(ddof=1)/np.sqrt(len(d))*k:.5f}")
