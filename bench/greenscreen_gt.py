"""Alpha ground truth from green-screen videos, at the 640x480 crop the other benchmarks use.

usage: .venv/bin/python bench/greenscreen_gt.py OUT_DIR [--every N] [--eval NAME,...] [--height H] VIDEO...
Writes OUT_DIR/frames/<id>.jpg, OUT_DIR/alpha/<id>.png (8-bit) and OUT_DIR/index.tsv, where <id> is
<video stem>_<frame number>. Both images are the centre 4:3 crop of cutout.to_640x480, resized to H px high (default
480). A larger H keeps the outline sharp enough to see the stair-steps of an upscaled 256x256 mask (#220).

The key is the green excess e = g - max(r, b), blurred by BLUR px. The screen level varies across the frame (the lower
corners are darker), so it is estimated per pixel: `hi` is the PERCENTILE-th percentile of e over the two top corner
patches of the full frame, pixels with e > SCREEN x hi count as screen, and their e is averaged at 1/PLATE_SCALE size
with a Gaussian of PLATE_SIGMA. alpha = 1 - clip(e / (CLEAR x level), 0, 1), so skin and clothes (e <= 0) are opaque and
the screen is clear. The key runs at full resolution before the crop is shrunk, so the shrink averages it into a soft
edge. `corner_alpha` in the index is the mean alpha left on the corner patches: screen that failed to key.
Videos named by --eval are marked split=eval and the rest split=train, so training and evaluation never share a clip.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cutout import crop_box

CORNER = 96
PERCENTILE = 20
BLUR = 1.5
SCREEN = 0.5
CLEAR = 0.8
PLATE_SCALE = 8
PLATE_SIGMA = 8


def key(bgr):
    b, g, r = (bgr[..., i].astype(np.float32) for i in range(3))
    excess = cv2.GaussianBlur(g - np.maximum(r, b), (0, 0), BLUR)
    patches = np.concatenate([excess[:CORNER, :CORNER].ravel(), excess[:CORNER, -CORNER:].ravel()])
    hi = max(1.0, float(np.percentile(patches, PERCENTILE)))
    plate = background_level(excess, hi)
    alpha = 1.0 - np.clip(excess / (CLEAR * plate), 0.0, 1.0)
    corner_alpha = float(np.concatenate([alpha[:CORNER, :CORNER].ravel(), alpha[:CORNER, -CORNER:].ravel()]).mean())
    return alpha, hi, corner_alpha


def background_level(excess, hi):
    small = cv2.resize(excess, None, fx=1 / PLATE_SCALE, fy=1 / PLATE_SCALE, interpolation=cv2.INTER_AREA)
    screen = (small > SCREEN * hi).astype(np.float32)
    num = cv2.GaussianBlur(small * screen, (0, 0), PLATE_SIGMA)
    den = cv2.GaussianBlur(screen, (0, 0), PLATE_SIGMA)
    level = np.where(den > 1e-3, num / np.maximum(den, 1e-3), hi)
    return np.maximum(cv2.resize(level, excess.shape[::-1], interpolation=cv2.INTER_LINEAR), 1.0)


def run(job):
    video, out, every, split, height = job
    size = (height * 4 // 3, height)

    def crop(img):
        return img.crop(crop_box(*img.size)).resize(size, Image.LANCZOS)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    rows, n = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if n % every == 0:
            fid = f"{video.stem}_{n:05d}"
            alpha, hi, corner_alpha = key(bgr)
            crop(Image.fromarray(bgr[..., ::-1])).save(out / "frames" / f"{fid}.jpg", quality=95)
            crop(Image.fromarray(np.round(alpha * 255).astype(np.uint8))).save(out / "alpha" / f"{fid}.png")
            rows.append(f"{fid}\t{video.stem}\t{n}\t{split}\t{hi:.1f}\t{corner_alpha:.4f}")
        n += 1
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--eval", default="")
    p.add_argument("--height", type=int, default=480)
    args = p.parse_args()
    for sub in ("frames", "alpha"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    held_out = set(filter(None, args.eval.split(",")))
    jobs = [(v, args.out, args.every, "eval" if v.stem in held_out else "train", args.height) for v in args.videos]
    with ThreadPoolExecutor(len(jobs)) as pool:
        rows = [r for rs in pool.map(run, jobs) for r in rs]
    header = "id\tvideo\tframe\tsplit\thi\tcorner_alpha\n"
    (args.out / "index.tsv").write_text(header + "".join(r + "\n" for r in rows))
    print(f"{len(rows)} frames from {len(jobs)} videos")


if __name__ == "__main__":
    main()
