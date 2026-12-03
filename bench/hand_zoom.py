"""Re-run multiclass on a square around each hand and paste it back (#156).

usage (from kirinuki/):
  .venv/bin/python bench/hand_zoom.py hand GT_DIR OUT_DIR K[,K...]
  .venv/bin/python bench/hand_zoom.py hagrid LIST OUT_DIR K[,K...]
  .venv/bin/python bench/hand_zoom.py ep ROOT IDS OUT_DIR K[,K...]

The jobs are the frames bench/refine_guided.py reads: hand takes every image in GT_DIR/index.json, hagrid every image
in data/hagrid_v1/LIST.txt (both framed 640x480 as bench/cutout.py does), ep ROOT/images/<id>.jpg whole. `{list}` in
OUT_DIR becomes the entry's list and `{k}` the K. MediaPipe multiclass runs once on the whole frame, then HandLandmarker
(up to 2 hands) gives the landmarks. For each hand, a square with side K times the landmark extent, centred on the
landmark box and clipped to the frame, runs again; the result is pasted back with a linear blend over the outer
FEATHER pixels (of a 640-wide frame). Where two squares overlap, their estimates are averaged by blend weight, so
the result does not depend on the order of the hands. K = 0 writes the one-pass mask. Masks are <stem>.png person probabilities at
frame size. A crop of only the hand is not a person to multiclass: K below 3 loses the hand (#156).
"""
import json
import sys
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


def image(rgb):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def hand_boxes(detector, rgb, k):
    h, w, _ = rgb.shape
    for hand in detector.detect(image(rgb)).hand_landmarks:
        lm = np.array([(q.x * w, q.y * h) for q in hand])
        c, r = (lm.min(0) + lm.max(0)) / 2, (lm.max(0) - lm.min(0)).max() * k / 2
        x0, y0, x1, y1 = int(max(0, c[0] - r)), int(max(0, c[1] - r)), int(min(w, c[0] + r)), int(min(h, c[1] + r))
        if x1 - x0 >= MIN_SIDE and y1 - y0 >= MIN_SIDE:
            yield x0, y0, x1, y1


def zoomed(person, detector, rgb, full, k):
    num, den = np.zeros_like(full), np.zeros_like(full)
    feather = FEATHER * rgb.shape[1] / 640
    for x0, y0, x1, y1 in hand_boxes(detector, rgb, k):
        yy, xx = np.mgrid[y0:y1, x0:x1]
        wgt = np.clip(np.minimum.reduce([xx - x0, x1 - 1 - xx, yy - y0, y1 - 1 - yy]) / feather, 0, 1)
        num[y0:y1, x0:x1] += wgt * person(rgb[y0:y1, x0:x1])
        den[y0:y1, x0:x1] += wgt
    zoom = np.divide(num, den, out=full.copy(), where=den > 0)
    alpha = np.minimum(den, 1)
    return alpha * zoom + (1 - alpha) * full


def run(jobs, out_dir, ks):
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(KIRINUKI / "models" / "selfie_multiclass_256x256.tflite")),
        output_confidence_masks=True))
    detector = landmarker()

    def person(rgb):
        return 1.0 - seg.segment(image(rgb)).confidence_masks[0].numpy_view().squeeze()

    done = 0
    for rgb, name, stem in jobs:
        full = person(rgb)
        for k in ks:
            p = full if float(k) == 0 else zoomed(person, detector, rgb, full, float(k))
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
    if a[:1] == ["hand"] and len(a) == 4:
        entries = json.loads((Path(a[1]) / "index.json").read_text())["masks"]
        jobs = hagrid_jobs([(e["image"], e["list"]) for e in entries])
    elif a[:1] == ["hagrid"] and len(a) == 4:
        jobs = hagrid_jobs([(p, a[1]) for p in (HAGRID / f"{a[1]}.txt").read_text().split()])
    elif a[:1] == ["ep"] and len(a) == 5:
        jobs = ep_jobs(a[1], a[2])
    else:
        raise SystemExit(__doc__)
    run(jobs, a[-2], a[-1].split(","))


if __name__ == "__main__":
    main()
