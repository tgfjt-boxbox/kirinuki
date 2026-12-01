import sys
from pathlib import Path
import numpy as np
from PIL import Image
C = Path("../.cache"); R = Path("data/easyportrait")
ids = (R / "ids_head1500.txt").read_text().split()
pairs = [(a, b) for a, b in (x.split(":") for x in sys.argv[1:])]
S = {"sg_e0": "ep_sg_e0"}
for a, b in pairs: S[a] = f"ep_sg_ft_e8_lr3e4_{a}_f16"; S[b] = f"ep_sg_ft_e8_lr3e4_{b}_f16"
fp = {k: [] for k in S}; fn = {k: [] for k in S}; io = {k: [] for k in S}
for i in ids:
    gt = np.array(Image.open(R/"test"/f"{i}.png")) > 0
    for k, d in S.items():
        p = np.asarray(Image.open(C/"zsg"/d/f"{i}.png").convert("L").resize(gt.shape[::-1], Image.BILINEAR)) / 255.0 >= 0.5
        io[k].append((p & gt).sum() / (p | gt).sum()); fp[k].append((p & ~gt).sum() / gt.size); fn[k].append((~p & gt).sum() / gt.size)
print(f"{len(ids)} images")
for k in S:
    print(f"{k}\tFP {np.mean(fp[k])*100:.3f}%\tFN {np.mean(fn[k])*100:.3f}%\tmean image IoU {np.mean(io[k]):.5f}")
for a, b in pairs:
    for m, v, s in (("IoU", io, 1), ("FN", fn, 100), ("FP", fp, 100)):
        d = np.array(v[a]) - np.array(v[b])
        print(f"{a} - {b}: {m} {d.mean()*s:+.5f} se {d.std(ddof=1)/np.sqrt(len(d))*s:.5f}")
