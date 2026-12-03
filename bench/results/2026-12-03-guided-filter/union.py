"""Per-pixel max of the model's mask and its guided-filter refinement: keep what the filter adds, never what it removes.

usage: .venv/bin/python -I union.py MASK_DIR REFINED_DIR OUT_DIR [--flat]
REFINED_DIR holds <list>/<stem>.png (or <stem>.png with --flat) from bench/refine_guided.py; MASK_DIR the same names at
any size, resized bilinearly to the refined size.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

args = [a for a in sys.argv[1:] if a != "--flat"]
mask_dir, refined_dir, out_dir = map(Path, args)
done = 0
for f in sorted(refined_dir.glob("*.png" if len(args) < len(sys.argv) - 1 else "*/*.png")):
    rel = f.relative_to(refined_dir)
    q = np.asarray(Image.open(f), np.uint8)
    p = np.asarray(Image.open(mask_dir / rel).convert("L").resize(q.shape[::-1], Image.BILINEAR), np.uint8)
    (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.maximum(p, q)).save(out_dir / rel)
    done += 1
print(f"union of {done} masks")
