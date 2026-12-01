from pathlib import Path
import numpy as np
from PIL import Image
C = Path("../.cache"); R = Path("data/easyportrait")
ids = (R / "ids_head1500.txt").read_text().split()
S = {"multiclass (browser)": C/"zbg/gpu", "sg_e0": C/"zsg/ep_sg_e0", "sg_ft_e8_lr3e4_s0": C/"zsg/ep_sg_ft_e8_lr3e4_s0_f16"}
fp = {k: [] for k in S}; fn = {k: [] for k in S}; io = {k: [] for k in S}
for i in ids:
    gt = np.array(Image.open(R/"test"/f"{i}.png")) > 0
    for k, d in S.items():
        p = np.asarray(Image.open(d/f"{i}.png").convert("L").resize(gt.shape[::-1], Image.BILINEAR)) / 255.0 >= 0.5
        io[k].append((p & gt).sum() / (p | gt).sum()); fp[k].append((p & ~gt).sum() / gt.size); fn[k].append((~p & gt).sum() / gt.size)
for k in S:
    print(f"{k}\tFP {np.mean(fp[k])*100:.3f}%\tFN {np.mean(fn[k])*100:.3f}%\tmean image IoU {np.mean(io[k]):.5f}")
for a, b in (("sg_ft_e8_lr3e4_s0", "sg_e0"), ("sg_ft_e8_lr3e4_s0", "multiclass (browser)"), ("sg_e0", "multiclass (browser)")):
    d = np.array(io[a]) - np.array(io[b]); print(f"{a} - {b}: IoU {d.mean():+.5f} se {d.std(ddof=1)/np.sqrt(len(d)):.5f}")
