"""usage (from kirinuki/): train/hand_box_mask.py LIMIT START COUNT [NAME GROW] -> .cache/train-data/hagrid_teacher_NAME_box/<stem>.png
255 inside each HandLandmarker hand box grown GROW times about its centre (the boxes of teacher_NAME), 0 elsewhere."""
import sys
from pathlib import Path
import mediapipe as mp, numpy as np
from PIL import Image
sys.path.insert(0, "train"); sys.path.insert(0, "bench")
from run import SOURCES, ORG
from finger_core import landmarker
NAME, GROW = (sys.argv[4], float(sys.argv[5])) if len(sys.argv) > 4 else ("hyb4", 2.2)
lines = Path("data/hagrid_v1/train_500.txt").read_text().split()[:int(sys.argv[1])][int(sys.argv[2]):int(sys.argv[2]) + int(sys.argv[3])]
ref, out = ORG / ".cache/train-data/hagrid_teacher_e8z4k", ORG / f".cache/train-data/hagrid_teacher_{NAME}_box"
out.mkdir(exist_ok=True)
det = landmarker()
boxes = 0
for l in lines:
    stem = Path(l).stem
    if (out / f"{stem}.png").exists(): continue
    w, h = Image.open(ref / f"{stem}.png").size
    im = Image.open(SOURCES["hagrid"](l)).convert("RGB")
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(im.resize((w, h)))))
    o = np.zeros((h, w), np.uint8)
    for lm in res.hand_landmarks:
        xs, ys = np.array([q.x for q in lm]) * w, np.array([q.y for q in lm]) * h
        cx, cy, r = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, GROW / 2 * max(xs.max() - xs.min(), ys.max() - ys.min())
        x0, x1, y0, y1 = (int(np.clip(v, 0, m)) for v, m in ((cx - r, w), (cx + r, w), (cy - r, h), (cy + r, h)))
        o[y0:y1, x0:x1] = 255
        boxes += 1
    Image.fromarray(o).save(out / f"{stem}.png")
print(f"images {len(lines)} boxes {boxes}")
