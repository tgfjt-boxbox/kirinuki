"""Room between the hand landmarks and the edge of their K=6 fitted box, on the first frame of each fast-lag clip.

usage (from kirinuki/, PYTHONPATH=bench): .venv/bin/python bench/results/2026-12-05-fast-lag/margin.py LIST...
The pan moves the content up and left, so a held box loses the hand once the content has moved by the room on the
top or left side. Prints that room in pixels per hand and how many frames of a 16 or 32 px step it covers.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from cutout import to_640x480
from hand_zoom import image, landmarker, square

W, H, SCALE = 640, 480, 1.6

detector = landmarker()
for path in sys.argv[1:]:
    rooms = []
    for line in Path(path).read_text().split()[:300]:
        base = to_640x480(Image.open(Path(path).parent / line).convert("RGB"))
        rgb = np.array(base.resize((round(W * SCALE), round(H * SCALE)), Image.BILINEAR))[:H, :W]
        for hand in detector.detect(image(np.ascontiguousarray(rgb))).hand_landmarks:
            lm = np.array([(q.x * W, q.y * H) for q in hand])
            box = square(lm.min(0), lm.max(0), 6, W, H, fit=True)
            if box:
                rooms.append(min(lm[:, 0].min() - box[0], lm[:, 1].min() - box[1]))
    r = np.array(rooms)
    print(f"{Path(path).stem}: hands {len(r)}, room px p10 {np.percentile(r, 10):.0f}, p50 {np.median(r):.0f}; "
          f"share of hands lost after 32 px {np.mean(r < 32):.2f}, 64 px {np.mean(r < 64):.2f}, "
          f"128 px {np.mean(r < 128):.2f}, 224 px {np.mean(r < 224):.2f}")
