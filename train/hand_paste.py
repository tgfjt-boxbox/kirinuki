"""Training pastes for the hand-near-camera failure (#237, #238). Paste one or two open HaGRID palms (palm, stop,
stop_inverted, four), cut out, enlarged to 0.6-1.0 of the frame and fingers up, in front of an EasyPortrait person,
wrist near the bottom edge. Two hands 40% of the time.

Hand alpha = HaGRID teacher mask, its 0.35-0.65 ramp stretched to 0-1 so the enlarged edge carries no background halo,
inside the landmark hull grown 1.35x about its centre. Target = max(person teacher, hand alpha).
usage (from kirinuki/): .venv/bin/python train/hand_paste.py ../.cache/train-data/hpaste2_frames \
    ../.cache/train-data/hpaste2_teacher_e8z4k ../.cache/train-data/hpaste2_ids.txt [N=4000] [SEED=0]
"""
import math
import random
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "bench")
from finger_core import landmarker  # noqa: E402

S = 384
out_f, out_t, out_l = map(Path, sys.argv[1:4])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 0)
out_f.mkdir(parents=True, exist_ok=True)
out_t.mkdir(parents=True, exist_ok=True)


def convex_hull(pts):
    pts = sorted(set(pts))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


det = landmarker()
pool = []
for line in Path("data/hagrid_v1/train_500.txt").read_text().split():
    if line.split("/")[2] not in ("train_val_palm", "train_val_stop", "train_val_stop_inverted", "train_val_four"):
        continue
    img = Image.open(Path("data/hagrid_v1") / line).convert("RGB")
    w, h = img.size
    for pts in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img))).hand_landmarks:
        xy = [(p.x * w, p.y * h) for p in pts]
        cx, cy = np.mean(xy, 0)
        grown = [(cx + 1.35 * (x - cx), cy + 1.35 * (y - cy)) for x, y in convex_hull(xy)]
        region = Image.new("L", (w, h), 0)
        ImageDraw.Draw(region).polygon(grown, fill=255)
        teacher = Image.open(Path("../.cache/train-data/hagrid_teacher_e8z4k") / f"{Path(line).stem}.png").convert("L").resize((w, h))
        alpha = np.minimum(np.asarray(teacher), np.asarray(region))
        if alpha.max() < 128:
            continue
        pool.append((line, xy))
print(len(pool), "hands", flush=True)

ids = Path("data/easyportrait_train/ids_4000.txt").read_text().split()
rng.shuffle(ids)
kept = []
def hand_layer(line, xy, cx_frac):
    img = Image.open(Path("data/hagrid_v1") / line).convert("RGB")
    w, h = img.size
    cx, cy = np.mean(xy, 0)
    grown = [(cx + 1.35 * (x - cx), cy + 1.35 * (y - cy)) for x, y in convex_hull(xy)]
    region = Image.new("L", (w, h), 0)
    ImageDraw.Draw(region).polygon(grown, fill=255)
    teacher = Image.open(Path("../.cache/train-data/hagrid_teacher_e8z4k") / f"{Path(line).stem}.png").convert("L").resize((w, h))
    rgba = img.copy()
    soft = np.minimum(np.asarray(teacher), np.asarray(region)).astype(np.float32) / 255
    rgba.putalpha(Image.fromarray((np.clip((soft - 0.35) / 0.3, 0, 1) * 255).astype(np.uint8)))
    (wx, wy), (mx, my) = xy[0], xy[9]
    angle = math.degrees(math.atan2(mx - wx, -(my - wy))) + rng.uniform(-30, 30)
    rot = rgba.rotate(angle, resample=Image.BILINEAR, center=(wx, wy), expand=False)
    a = math.radians(angle)
    rxy = [(wx + (x - wx) * math.cos(a) + (y - wy) * math.sin(a), wy - (x - wx) * math.sin(a) + (y - wy) * math.cos(a)) for x, y in xy]
    ext = max(max(p[0] for p in rxy) - min(p[0] for p in rxy), max(p[1] for p in rxy) - min(p[1] for p in rxy))
    k = rng.uniform(0.6, 1.0) * S / ext
    big = rot.resize((round(w * k), round(h * k)), Image.BILINEAR)
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    layer.paste(big, (round(cx_frac * S - wx * k), round(rng.uniform(0.95, 1.15) * S - wy * k)))
    return layer


for pid in ids[:n]:
    bg = Image.open(Path("data/easyportrait_train/images") / f"{pid}.jpg").convert("RGB").resize((S, S), Image.BILINEAR)
    target = np.asarray(Image.open(Path("../.cache/train-data/ep_train_teacher_e8z4k") / f"{pid}.png").convert("L").resize((S, S), Image.BILINEAR))
    spots = [rng.uniform(0.1, 0.4), rng.uniform(0.6, 0.9)] if rng.random() < 0.4 else [rng.uniform(0.1, 0.9)]
    for cx_frac in spots:
        layer = hand_layer(*rng.choice(pool), cx_frac)
        bg.paste(layer, (0, 0), layer)
        target = np.maximum(target, np.asarray(layer.getchannel("A")))
    target = Image.fromarray(target)
    stem = f"hq_{pid}"
    bg.save(out_f / f"{stem}.jpg", quality=95)
    target.save(out_t / f"{stem}.png")
    kept.append(stem)
out_l.write_text("\n".join(kept) + "\n")
print(len(kept), "pastes", flush=True)
