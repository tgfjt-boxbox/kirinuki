"""Keep what the guided filter adds, only around each hand (#154).

usage (from kirinuki/):
  .venv/bin/python bench/hand_union.py hand GT_DIR MASK_DIR REFINED_DIR OUT_DIR K[,K...]
  .venv/bin/python bench/hand_union.py hagrid LIST MASK_DIR REFINED_DIR OUT_DIR K[,K...]
  .venv/bin/python bench/hand_union.py ep ROOT IDS MASK_DIR REFINED_DIR OUT_DIR K[,K...]

The frames are those of bench/hand_zoom.py. MASK_DIR holds the model's <stem>.png person probabilities at any size,
REFINED_DIR their bench/refine_guided.py output at frame size. Inside each HandLandmarker square (side K times the
landmark extent, as in bench/hand_zoom.py) the output is the per-pixel max of the two; elsewhere it is the model's
mask resized bilinearly to the frame. `{list}` and `{k}` in the dirs work as in bench/hand_zoom.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from finger_core import landmarker
from hand_zoom import HAGRID, ep_jobs, hagrid_jobs, hand_boxes


def run(jobs, mask_dir, refined_dir, out_dir, ks):
    detector = landmarker()
    done = 0
    for rgb, name, stem in jobs:
        h, w, _ = rgb.shape
        p = np.asarray(Image.open(Path(mask_dir.replace("{list}", name)) / f"{stem}.png").convert("L")
                       .resize((w, h), Image.BILINEAR), np.uint8)
        q = np.asarray(Image.open(Path(refined_dir.replace("{list}", name)) / f"{stem}.png"), np.uint8)
        for k in ks:
            out = p.copy()
            for x0, y0, x1, y1 in hand_boxes(detector, rgb, float(k)):
                out[y0:y1, x0:x1] = np.maximum(p[y0:y1, x0:x1], q[y0:y1, x0:x1])
            d = Path(out_dir.replace("{list}", name).replace("{k}", k))
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(out).save(d / f"{stem}.png")
        done += 1
    print(f"wrote {done} frames for K {','.join(ks)}")


def main():
    a = sys.argv[1:]
    if a[:1] == ["hand"] and len(a) == 6:
        entries = json.loads((Path(a[1]) / "index.json").read_text())["masks"]
        jobs = hagrid_jobs([(e["image"], e["list"]) for e in entries])
    elif a[:1] == ["hagrid"] and len(a) == 6:
        jobs = hagrid_jobs([(p, a[1]) for p in (HAGRID / f"{a[1]}.txt").read_text().split()])
    elif a[:1] == ["ep"] and len(a) == 7:
        jobs = ep_jobs(a[1], a[2])
    else:
        raise SystemExit(__doc__)
    run(jobs, *a[-4:-1], a[-1].split(","))


if __name__ == "__main__":
    main()
