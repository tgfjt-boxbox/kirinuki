"""usage (from kirinuki/): scene.py NAME...  -> mean frame IoU over all 163 frames, outside and inside the 30sec-hands 440-540 scene"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

gt_dir, z = Path("data/gt1080"), Path("../.cache/kirinuki/z224")
scene = {f"30sec-hands_{i:05d}" for i in range(440, 550, 10)}
for n in sys.argv[1:]:
    inside, outside = [], []
    for a in sorted((gt_dir / "alpha").glob("*.png")):
        gt = np.asarray(Image.open(a)) >= 128
        p = np.asarray(Image.open(z / n / a.name).convert("L").resize(gt.shape[::-1])) >= 128
        (inside if a.stem in scene else outside).append((gt & p).sum() / (gt | p).sum())
    print(f"{n:18s} outside {np.mean(outside):.4f} ({len(outside)})  scene {np.mean(inside):.4f} ({len(inside)})")
