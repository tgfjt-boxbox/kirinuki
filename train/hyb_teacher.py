"""usage (from kirinuki/): train/hyb_teacher.py LIMIT START COUNT [NAME GROW] -> .cache/train-data/hagrid_teacher_NAME/<stem>.png
The original selfie_segmenter at its native 256 everywhere, the e8z4k teacher inside each HandLandmarker hand box grown GROW times about
its centre; an image with no hand found keeps the e8z4k teacher. Links ep_train and hpaste2 teachers unchanged.

This only labels HaGRID. The ep_train link points at ep_train_teacher_e8zgg4k, which is NOT a model's output: it holds
EasyPortrait's own human ground-truth masks (bench/results/2026-12-01-selfie-ep4k/gt_masks.py reads
data/easyportrait_train/masks). So weights trained with --teacher teacher_hyb* learn the EasyPortrait train split from
its human labels, not from a teacher model; their EasyPortrait score cannot be read as a teacher's reach (#361)."""
import sys
from pathlib import Path
import mediapipe as mp, numpy as np, torch
from PIL import Image
sys.path.insert(0, "train"); sys.path.insert(0, "bench")
from run import SOURCES, SegmenterPerson, ORG
from finger_core import landmarker
NAME, GROW = (sys.argv[4], float(sys.argv[5])) if len(sys.argv) > 4 else ("hyb4", 2.2)
lines = Path("data/hagrid_v1/train_500.txt").read_text().split()[:int(sys.argv[1])][int(sys.argv[2]):int(sys.argv[2]) + int(sys.argv[3])]
src, out = ORG / ".cache/train-data/hagrid_teacher_e8z4k", ORG / f".cache/train-data/hagrid_teacher_{NAME}"
out.mkdir(exist_ok=True)
for s in ("ep_train", "hpaste2"):
    link = ORG / f".cache/train-data/{s}_teacher_{NAME}"
    if not link.exists():
        link.symlink_to(f"{s}_teacher_e8z4k")
seg, det = SegmenterPerson(256).eval(), landmarker()
hands = boxes = missed = 0
for k in range(0, len(lines), 16):
    chunk = [l for l in lines[k:k + 16] if not (out / f"{Path(l).stem}.png").exists()]
    if not chunk: continue
    imgs = [Image.open(SOURCES["hagrid"](l)).convert("RGB") for l in chunk]
    x = torch.stack([torch.from_numpy(np.array(im.resize((256, 256), Image.BILINEAR))).permute(2, 0, 1) for im in imgs]).float() / 127.5 - 1
    with torch.no_grad():
        p = torch.sigmoid(seg(x))[:, 0].numpy()
    for l, im, pi in zip(chunk, imgs, p):
        stem = Path(l).stem
        t = np.asarray(Image.open(src / f"{stem}.png").convert("RGB").getchannel("R"))
        h, w = t.shape
        o = np.asarray(Image.fromarray((pi * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)).copy()
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(im.resize((w, h)))))
        hands += 1
        if not res.hand_landmarks:
            o = t.copy()
            missed += 1
        for lm in res.hand_landmarks:
            xs, ys = np.array([q.x for q in lm]) * w, np.array([q.y for q in lm]) * h
            cx, cy, r = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, GROW / 2 * max(xs.max() - xs.min(), ys.max() - ys.min())
            x0, x1, y0, y1 = (int(np.clip(v, 0, m)) for v, m in ((cx - r, w), (cx + r, w), (cy - r, h), (cy + r, h)))
            o[y0:y1, x0:x1] = t[y0:y1, x0:x1]
            boxes += 1
        Image.fromarray(o).convert("RGB").save(out / f"{stem}.png")
print(f"images {hands} hand boxes {boxes} no hand (teacher kept) {missed}")
