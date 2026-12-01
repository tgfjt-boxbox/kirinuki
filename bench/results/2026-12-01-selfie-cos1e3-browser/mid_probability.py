"""Share of pixels with a mid probability (0.1 to 0.9), and FP / FN at 0.5, inside the Open Images hand crops.

usage: PYTHONPATH=bench .venv/bin/python -I bench/results/2026-12-01-selfie-cos1e3-browser/mid_probability.py NAME=MASK_DIR...
Same boxes and crops as bench/eval_hand_shape.py. Shares are over all crop pixels pooled.
"""
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "bench")
import eval_hand_shape as E

dirs = dict(a.split("=", 1) for a in sys.argv[1:])
acc = {n: np.zeros(4) for n in dirs}
for image_id, items in sorted(E.boxes().items()):
    size = Image.open(E.ROOT / "test-images" / f"{image_id}.jpg").size
    gts = [(E.padded(box, *size), E.gt_union(masks, size, {})) for box, masks in items]
    for n, d in dirs.items():
        p = np.asarray(Image.open(f"{d}/{image_id}.png").convert("L").resize(size, Image.BILINEAR), np.float32) / 255
        for sl, gt in gts:
            c, g = p[sl], gt[sl]
            acc[n] += [((c > 0.1) & (c < 0.9)).sum(), c.size, ((c >= 0.5) & ~g).sum(), ((c < 0.5) & g).sum()]
for n, (mid, total, fp, fn) in acc.items():
    print(f"{n} mid(0.1-0.9) {mid / total:.3f}  FP {fp / total:.3f}  FN {fn / total:.3f}")
