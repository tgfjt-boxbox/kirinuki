"""usage (from kirinuki/): python3 bench/results/2026-12-14-npm-video/scene.py NAME=MASK_DIR...
Mean frame IoU against data/gt1080/alpha (163 frames, masks cut at 0.5) inside the 30sec-hands 440-540 scene (11 frames)
and outside it (152 frames). A mask is resized to the alpha's size first."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

gt_dir = Path("data/gt1080")
scene = {f"30sec-hands_{i:05d}" for i in range(440, 550, 10)}
for arg in sys.argv[1:]:
    name, d = arg.split("=")
    inside, outside = [], []
    for a in sorted((gt_dir / "alpha").glob("*.png")):
        gt = np.asarray(Image.open(a)) >= 128
        p = np.asarray(Image.open(Path(d) / a.name).convert("L").resize(gt.shape[::-1])) >= 128
        (inside if a.stem in scene else outside).append((gt & p).sum() / (gt | p).sum())
    print(f"{name:18s} outside {np.mean(outside):.4f} ({len(outside)})  scene {np.mean(inside):.4f} ({len(inside)})")
