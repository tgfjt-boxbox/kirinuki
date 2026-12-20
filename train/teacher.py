"""Label generated frames with the Apache-2.0-only teacher `zr75` (#331, #335).

Uses only selfie_segmenter, selfie_multiclass_256x256 and HandLandmarker (all Apache-2.0), run through train/run.py's
PyTorch ports at 256 with no fine-tuning. For each frame:

- base: selfie_segmenter on the whole frame.
- inside each hand box grown 6x: the max of the base and multiclass (on the frame and on the frame padded into a 2x black
  canvas), with multiclass's 0.9 level moved to 0.5 so its wide soft edge does not fatten the person.
- the max of that and multiclass run on each hand box grown 3x (a square crop squashed to 256, so the hand is seen large),
  with its 0.75 level moved to 0.5.

usage (from kirinuki/): .venv/bin/python -I train/teacher.py NAME K N
labels shard K of N of .cache/train-out/gen/NAME/[a-z]*.jpg (train/gen.py) and writes, under .cache/train-data/:
commons_frames/<id>.jpg (stops if <id>.jpg holds another image), commons_teacher_zr75/<id>.png (person probability) and commons_teacher_zr75_box/<id>.png
(255 inside each hand box grown 1.3x, for --box-weight). Train on them with run.py --data commons:LIST --teacher teacher_zr75.
"""
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "train")
sys.path.insert(0, "bench")
from finger_core import landmarker
from run import ORG, build

SEG = build({"init": "selfie_segmenter", "size": 256}).eval()
MC = build({"init": "multiclass"}).eval()
DET = landmarker()


def run_at(model, arr):
    """person probability (uint8) of `model` on `arr` squashed to 256, resized back to arr's size"""
    x = torch.from_numpy(np.asarray(Image.fromarray(arr).resize((256, 256), Image.BILINEAR)).copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, 0].numpy()
    return np.asarray(Image.fromarray(np.round(p * 255).astype(np.uint8)).resize(arr.shape[1::-1], Image.BILINEAR))


def hands(a):
    h, w = a.shape[:2]
    r = DET.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(a)))
    return [(np.array([q.x for q in lm]) * w, np.array([q.y for q in lm]) * h) for lm in r.hand_landmarks]


def box(h, w, xs, ys, grow):
    """y0, y1, x0, x1 of the square about the landmarks' centre, `grow` times their larger side, clipped to the frame"""
    cx, cy, r = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, grow / 2 * max(xs.max() - xs.min(), ys.max() - ys.min())
    return int(np.clip(cy - r, 0, h)), int(np.clip(cy + r, 0, h)), int(np.clip(cx - r, 0, w)), int(np.clip(cx + r, 0, w))


def remap(m, t):
    """move the level t of a uint8 probability to 0.5, linearly on each side"""
    x = m.astype(np.float32) / 255
    return np.round(255 * np.clip(np.where(x < t, x / t * 0.5, 0.5 + (x - t) / (1 - t) * 0.5), 0, 1)).astype(np.uint8)


def teach(a):
    """(teacher, hand box mask) for an RGB frame"""
    h, w = a.shape[:2]
    hs = hands(a)
    ss = run_at(SEG, a)
    out, bx, zoom = ss.copy(), np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    if not hs:
        return out, bx
    ph, pw = h // 2, w // 2
    padded = run_at(MC, np.pad(a, ((ph, ph), (pw, pw), (0, 0))))[ph:ph + h, pw:pw + w]
    inside = np.maximum(ss, remap(np.maximum(run_at(MC, a), padded), 0.9))
    for xs, ys in hs:
        y0, y1, x0, x1 = box(h, w, xs, ys, 6)
        out[y0:y1, x0:x1] = inside[y0:y1, x0:x1]
        y0, y1, x0, x1 = box(h, w, xs, ys, 1.3)
        bx[y0:y1, x0:x1] = 255
        y0, y1, x0, x1 = box(h, w, xs, ys, 3)
        if y1 - y0 >= 8 and x1 - x0 >= 8:
            zoom[y0:y1, x0:x1] = np.maximum(zoom[y0:y1, x0:x1], run_at(MC, np.ascontiguousarray(a[y0:y1, x0:x1])))
    return np.maximum(out, remap(zoom, 0.75)), bx


def main():
    name, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.set_num_threads(2)
    d = ORG / ".cache/train-data"
    fr, te, bxd = d / "commons_frames", d / "commons_teacher_zr75", d / "commons_teacher_zr75_box"
    for p in (fr, te, bxd):
        p.mkdir(parents=True, exist_ok=True)
    files = sorted((ORG / ".cache/train-out/gen" / name).glob("[a-z]*.jpg"))
    done = 0
    for idx, f in enumerate(files):
        if idx % n != k or (te / f"{f.stem}.png").exists():
            continue
        a = np.asarray(Image.open(f).convert("RGB"))
        frame = fr / f"{f.stem}.jpg"
        if frame.exists() and np.abs(np.asarray(Image.open(frame).convert("RGB"), np.int16) - a).mean() > 2:
            sys.exit(f"{frame} is another image than {f}: give the set a prefix that no other source in commons_frames uses")
        t, bx = teach(a)
        if not frame.exists():
            Image.fromarray(a).save(frame, quality=92)
        Image.fromarray(t).save(te / f"{f.stem}.png")
        Image.fromarray(bx).save(bxd / f"{f.stem}.png")
        done += 1
    print(f"labelled {done} frames of {name} (shard {k}/{n})")


if __name__ == "__main__":
    main()
