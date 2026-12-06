"""Re-run multiclass on a square around each hand and paste it back (#156).

usage (from kirinuki/):
  .venv/bin/python bench/hand_zoom.py hand GT_DIR OUT_DIR K[,K...]
  .venv/bin/python bench/hand_zoom.py hagrid LIST OUT_DIR K[,K...]
  .venv/bin/python bench/hand_zoom.py ep ROOT IDS OUT_DIR K[,K...]
  any of the above with --first DIR

The jobs are the frames bench/refine_guided.py reads: hand takes every image in GT_DIR/index.json, hagrid every image
in data/hagrid_v1/LIST.txt (both framed 640x480 as bench/cutout.py does), ep ROOT/images/<id>.jpg whole. `{list}` in
OUT_DIR becomes the entry's list and `{k}` the K. MediaPipe multiclass runs once on the whole frame, then HandLandmarker
(up to 2 hands) gives the landmarks. For each hand, a square with side K times the landmark extent, centred on the
landmark box and clipped to the frame, runs again; the result is pasted back with a linear blend over the outer
FEATHER pixels (of a 640-wide frame). Where two squares overlap, their estimates are averaged by blend weight, so
the result does not depend on the order of the hands. K = 0 writes the one-pass mask. Masks are <stem>.png person probabilities at
frame size. A crop of only the hand is not a person to multiclass: K below 3 loses the hand (#156).
A K written Nf keeps each square whole: the side shrinks to the frame's shorter side and the centre moves inward instead of
the square being clipped to a rectangle that the second pass stretches. K = 6 overflowed in 863 of 1,000 HaGRID frames; 6f
lifts palm_300 fingers from +0.046 to +0.086 over the one-pass mask (#165). bench/browser/litert_gpu.js handBoxes always fits.
A K written sN takes the squares from the one-pass result instead of HandLandmarker (#161): the body-skin blobs (argmax channel 2,
4-connected on every SKIN_GRID-th pixel) that cover at least SKIN_MIN_SHARE of the grid and touch no face skin (channel 3), the
2 largest, each a square of N times its extent but no larger than the frame's shorter side. A blob touching the face is the
neck or chest. Without the cap a big blob's square overflows the frame and is clipped to a rectangle, which the second pass
stretches to a square: palm_300 fingers +0.031 instead of +0.064 (#161). bench/browser/litert_gpu.js
skinBoxes does the same on the 256x256 output. After sN, f moves each square inside the frame as Nf does, and m keeps
the larger person probability of the two passes inside the squares instead of replacing the first: s3fm cuts the
EasyPortrait IoU loss of s3 from -0.0072 to -0.0008 (bench/results/2026-12-04-skin-keep). The browser has neither yet.
h keeps only the skin squares that overlap the landmark extent of a hand HandLandmarker finds (#194). m after N keeps
the larger probability inside the hand squares as it does after sN.
The letters after sN or N may come in any order.
--first DIR takes the one-pass person probability from DIR/<stem>.png (any size, bilinear to the frame) instead of
the Python pass, so the second pass is pasted onto the browser's mask (#176). The squares still come from the Python pass.
"""
import json
import sys
from collections import deque
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

from cutout import to_640x480
from finger_core import landmarker

KIRINUKI = Path(__file__).resolve().parent.parent
HAGRID = KIRINUKI / "data" / "hagrid_v1"
FEATHER = 8
MIN_SIDE = 8
SKIN_GRID = 4
SKIN_MIN_SHARE = 0.002


def image(rgb):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def square(lo, hi, k, w, h, cap=np.inf, fit=False):
    c, r = (lo + hi) / 2, min((hi - lo).max() * k, cap) / 2
    if fit:
        r = min(r, w / 2, h / 2)
        c = np.clip(c, r, np.array([w, h]) - r)
    x0, y0, x1, y1 = int(max(0, c[0] - r)), int(max(0, c[1] - r)), int(min(w, c[0] + r)), int(min(h, c[1] + r))
    return (x0, y0, x1, y1) if x1 - x0 >= MIN_SIDE and y1 - y0 >= MIN_SIDE else None


def hand_extents(detector, rgb):
    """The landmark extents (lo, hi) of each detected hand, from which square makes the box."""
    h, w, _ = rgb.shape
    lms = [np.array([(q.x * w, q.y * h) for q in hand]) for hand in detector.detect(image(rgb)).hand_landmarks]
    return [(lm.min(0), lm.max(0)) for lm in lms]


def hand_boxes(detector, rgb, k, fit=False):
    h, w, _ = rgb.shape
    for lo, hi in hand_extents(detector, rgb):
        yield square(lo, hi, k, w, h, fit=fit)


def near_hands(boxes, hands):
    return [b for b in filter(None, boxes)
            if any(b[0] < hi[0] and lo[0] < b[2] and b[1] < hi[1] and lo[1] < b[3] for lo, hi in hands)]


def skin_blobs(category):
    skin, face = category == 2, category == 3
    h, w = skin.shape
    seen = np.zeros_like(skin)
    blobs = []
    for start in zip(*np.nonzero(skin)):
        if seen[start]:
            continue
        seen[start] = True
        queue, cells, touches_face = deque([start]), [], False
        while queue:
            y, x = queue.popleft()
            cells.append((x, y))
            for v, u in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= v < h and 0 <= u < w:
                    touches_face |= bool(face[v, u])
                    if skin[v, u] and not seen[v, u]:
                        seen[v, u] = True
                        queue.append((v, u))
        if not touches_face and len(cells) >= SKIN_MIN_SHARE * skin.size:
            blobs.append(np.array(cells))
    return sorted(blobs, key=len, reverse=True)[:2]


def skin_boxes(masks, k, fit=False):
    h, w = masks[0].shape
    category = np.argmax(np.stack(masks), 0)[::SKIN_GRID, ::SKIN_GRID]
    for cells in skin_blobs(category):
        yield square(cells.min(0) * SKIN_GRID, (cells.max(0) + 1) * SKIN_GRID, k, w, h, min(w, h), fit)


def zoomed(person, boxes, rgb, full, keep=False):
    num, den = np.zeros_like(full), np.zeros_like(full)
    feather = FEATHER * rgb.shape[1] / 640
    for x0, y0, x1, y1 in filter(None, boxes):
        yy, xx = np.mgrid[y0:y1, x0:x1]
        wgt = np.clip(np.minimum.reduce([xx - x0, x1 - 1 - xx, yy - y0, y1 - 1 - yy]) / feather, 0, 1)
        num[y0:y1, x0:x1] += wgt * person(rgb[y0:y1, x0:x1])
        den[y0:y1, x0:x1] += wgt
    zoom = np.divide(num, den, out=full.copy(), where=den > 0)
    if keep:
        zoom = np.maximum(zoom, full)
    alpha = np.minimum(den, 1)
    return alpha * zoom + (1 - alpha) * full


def run(jobs, out_dir, ks, first_dir=None):
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(KIRINUKI / "models" / "selfie_multiclass_256x256.tflite")),
        output_confidence_masks=True))
    detector = landmarker()

    def masks(rgb):
        # numpy_view points into MediaPipe's buffer, which the next segment call overwrites.
        return [m.numpy_view().squeeze().copy() for m in seg.segment(image(rgb)).confidence_masks]

    def person(rgb):
        return 1.0 - masks(rgb)[0]

    done = 0
    for rgb, name, stem in jobs:
        first = masks(rgb)
        full = 1.0 - first[0]
        if first_dir:
            img = Image.open(Path(first_dir) / f"{stem}.png").convert("L").resize(full.shape[::-1], Image.BILINEAR)
            full = np.asarray(img, np.float32) / 255.0
        for k in ks:
            if k.startswith("s"):
                n = float(k[1:].rstrip("fmh"))
                boxes = skin_boxes(first, n, "f" in k)
                if "h" in k:
                    boxes = near_hands(boxes, hand_extents(detector, rgb))
                p = zoomed(person, boxes, rgb, full, "m" in k)
            else:
                n = float(k.rstrip("fm"))
                p = full if n == 0 else zoomed(person, hand_boxes(detector, rgb, n, "f" in k), rgb, full, "m" in k)
            d = Path(out_dir.replace("{list}", name).replace("{k}", k))
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.round(np.clip(p, 0, 1) * 255).astype(np.uint8)).save(d / f"{stem}.png")
        done += 1
    print(f"wrote {done} frames for K {','.join(ks)}")


def hagrid_jobs(images):
    for path, name in images:
        yield np.array(to_640x480(Image.open(HAGRID / path).convert("RGB"))), name, Path(path).stem


def ep_jobs(root, ids):
    for i in Path(ids).read_text().split():
        yield np.array(Image.open(Path(root) / "images" / f"{i}.jpg").convert("RGB")), "", i


def main():
    a = sys.argv[1:]
    first_dir = None
    if "--first" in a:
        i = a.index("--first")
        first_dir = a[i + 1]
        del a[i:i + 2]
    if a[:1] == ["hand"] and len(a) == 4:
        entries = json.loads((Path(a[1]) / "index.json").read_text())["masks"]
        jobs = hagrid_jobs([(e["image"], e["list"]) for e in entries])
    elif a[:1] == ["hagrid"] and len(a) == 4:
        jobs = hagrid_jobs([(p, a[1]) for p in (HAGRID / f"{a[1]}.txt").read_text().split()])
    elif a[:1] == ["ep"] and len(a) == 5:
        jobs = ep_jobs(a[1], a[2])
    else:
        raise SystemExit(__doc__)
    run(jobs, a[-2], a[-1].split(","), first_dir)


if __name__ == "__main__":
    main()
