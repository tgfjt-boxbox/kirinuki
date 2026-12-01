from pathlib import Path
import numpy as np
from PIL import Image
C = Path("../.cache"); R = Path("data/easyportrait")
ids = Path("data/easyportrait/ids_head1500.txt").read_text().split()
S = {"base": C/"zbg/gpu", "e8zg_s0": C/"zsel/ep_head1500_e8zg_s0", "e8zg_s0zoom": C/"zsel/ep_head1500_e8zg_s0_zoom", "e8zgg_s0": C/"zsel/ep_head1500_e8zgg_s0", "e8zgg_s0zoom": C/"zsel/ep_head1500_e8zgg_s0_zoom", "e8zg_s1": C/"zsel/ep_head1500_e8zg_s1", "e8zgg_s1": C/"zsel/ep_head1500_e8zgg_s1", "e8zgg_s1zoom": C/"zsel/ep_head1500_e8zgg_s1_zoom"}
fp = {k: [] for k in S}; fn = {k: [] for k in S}; io = {k: [] for k in S}
for i in ids:
    gt = np.array(Image.open(R/"test"/f"{i}.png")) > 0
    for k, d in S.items():
        p = np.asarray(Image.open(d/f"{i}.png").convert("L").resize(gt.shape[::-1], Image.BILINEAR)) / 255.0 >= 0.5
        io[k].append((p & gt).sum() / (p | gt).sum()); fp[k].append((p & ~gt).sum() / gt.size); fn[k].append((~p & gt).sum() / gt.size)
b_fp, b_fn = np.array(fp["base"]), np.array(fn["base"])
for k in S:
    a, c = np.array(fp[k]), np.array(fn[k])
    d1, d2 = a - b_fp, c - b_fn
    print(f"{k}\tFP {a.mean()*100:.3f}%\tdFP {d1.mean()*100:+.4f}% se {d1.std(ddof=1)/np.sqrt(len(d1))*100:.4f}\tFN {c.mean()*100:.3f}%\tdFN {d2.mean()*100:+.4f}% se {d2.std(ddof=1)/np.sqrt(len(d2))*100:.4f}")
b=np.array(io["base"])
for k in S:
    d=np.array(io[k])-b; print(k, "mean image IoU %.5f"%np.mean(io[k]), "paired %+.5f se %.5f"%(d.mean(), d.std(ddof=1)/np.sqrt(len(d))))
b2=np.array(io["e8zg_s0zoom"]); d=np.array(io["e8zgg_s0zoom"])-b2
print("e8zgg_s0zoom vs e8zg_s0zoom paired %+.5f se %.5f"%(d.mean(), d.std(ddof=1)/np.sqrt(len(d))))
for a, b in [("e8zgg_s1", "e8zg_s1"), ("e8zgg_s1zoom", "e8zg_s0zoom"), ("e8zgg_s1zoom", "e8zgg_s1")]:
    d = np.array(io[a]) - np.array(io[b]); print(f"{a} vs {b} paired %+.5f se %.5f" % (d.mean(), d.std(ddof=1)/np.sqrt(len(d))))
