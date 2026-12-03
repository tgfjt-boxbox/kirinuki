"""Refine person masks along the full-resolution frame with a guided filter (He et al. 2010).

usage:
  .venv/bin/python bench/refine_guided.py hand GT_DIR MASK_DIR OUT_DIR RADIUS EPS [--gray]
  .venv/bin/python bench/refine_guided.py hagrid LIST MASK_DIR OUT_DIR RADIUS EPS [--gray]
  .venv/bin/python bench/refine_guided.py ep ROOT IDS MASK_DIR OUT_DIR RADIUS EPS [--gray]

hand: every image in GT_DIR/index.json (bench/hand_gt_candidates.py finalize), framed as bench/cutout.py does
(640x480). `{list}` in MASK_DIR and OUT_DIR becomes the entry's list. hagrid: every image in data/hagrid_v1/LIST.txt,
framed the same way (the lists bench/finger_paired.py scores). ep: ROOT/images/<id>.jpg whole, for each id
in the IDS file. MASK_DIR holds <stem>.png person probabilities at any size (bench/browser/litert_masks.html);
they are resized bilinearly to the frame, filtered with the frame as the guide, and written to OUT_DIR at frame
size. RADIUS is in pixels of a 640-wide frame and scales with the frame width; EPS is on [0, 1] intensities.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cutout import to_640x480


def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_gray(guide, p, r, eps):
    i = guide.mean(axis=2)
    mi, mp = box(i, r), box(p, r)
    a = (box(i * p, r) - mi * mp) / (box(i * i, r) - mi * mi + eps)
    b = mp - a * mi
    return box(a, r) * i + box(b, r)


def guided_color(guide, p, r, eps):
    h, w, _ = guide.shape
    mi = np.stack([box(guide[..., c], r) for c in range(3)], axis=-1)
    mp = box(p, r)
    cov_ip = np.stack([box(guide[..., c] * p, r) for c in range(3)], axis=-1) - mi * mp[..., None]
    sigma = np.empty((h, w, 3, 3), np.float32)
    for c in range(3):
        for d in range(c, 3):
            sigma[..., c, d] = sigma[..., d, c] = box(guide[..., c] * guide[..., d], r) - mi[..., c] * mi[..., d]
    a = np.linalg.solve(sigma + eps * np.eye(3, dtype=np.float32), cov_ip[..., None])[..., 0]
    b = mp - (a * mi).sum(axis=-1)
    return (np.stack([box(a[..., c], r) for c in range(3)], axis=-1) * guide).sum(axis=-1) + box(b, r)


def refine(rgb, prob, radius, eps, gray=False):
    r = max(1, round(radius * rgb.shape[1] / 640))
    guide = rgb.astype(np.float32) / 255
    out = (guided_gray if gray else guided_color)(guide, prob, r, eps)
    return np.clip(out, 0, 1)


def run(jobs, radius, eps, gray):
    done = 0
    for rgb, mask_path, out_path in jobs:
        h, w, _ = rgb.shape
        prob = np.asarray(Image.open(mask_path).convert("L").resize((w, h), Image.BILINEAR), np.float32) / 255
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(refine(rgb, prob, radius, eps, gray) * 255).astype(np.uint8)).save(out_path)
        done += 1
    print(f"refined {done} masks, radius {radius}, eps {eps}, {'gray' if gray else 'color'} guide")


HAGRID = Path(__file__).resolve().parent.parent / "data" / "hagrid_v1"


def hagrid_jobs(images, mask_dir, out_dir):
    for image, name in images:
        stem = Path(image).stem
        rgb = np.array(to_640x480(Image.open(HAGRID / image).convert("RGB")))
        yield rgb, Path(mask_dir.replace("{list}", name)) / f"{stem}.png", Path(out_dir.replace("{list}", name)) / f"{stem}.png"


def hand_jobs(gt_dir, mask_dir, out_dir):
    entries = json.loads((Path(gt_dir) / "index.json").read_text())["masks"]
    return hagrid_jobs([(e["image"], e["list"]) for e in entries], mask_dir, out_dir)


def list_jobs(name, mask_dir, out_dir):
    return hagrid_jobs([(i, name) for i in (HAGRID / f"{name}.txt").read_text().split()], mask_dir, out_dir)


def ep_jobs(root, ids, mask_dir, out_dir):
    for i in Path(ids).read_text().split():
        rgb = np.array(Image.open(Path(root) / "images" / f"{i}.jpg").convert("RGB"))
        yield rgb, Path(mask_dir) / f"{i}.png", Path(out_dir) / f"{i}.png"


def main():
    args = [a for a in sys.argv[1:] if a != "--gray"]
    gray = len(args) != len(sys.argv) - 1
    if args[:1] == ["hand"] and len(args) == 6:
        jobs = hand_jobs(*args[1:4])
    elif args[:1] == ["hagrid"] and len(args) == 6:
        jobs = list_jobs(*args[1:4])
    elif args[:1] == ["ep"] and len(args) == 7:
        jobs = ep_jobs(*args[1:5])
    else:
        raise SystemExit(__doc__)
    run(jobs, float(args[-2]), float(args[-1]), gray)


if __name__ == "__main__":
    main()
