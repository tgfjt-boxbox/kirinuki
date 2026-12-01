"""Hand-outline ground truth that a person picks instead of draws (#112, #118).

usage:
  .venv/bin/python bench/hand_gt_candidates.py build OUT_DIR [--per-list N] [LIST...]
  .venv/bin/python bench/hand_gt_candidates.py finalize OUT_DIR CHOICES.json GT_DIR

build: for the first N images of each LIST (data/hagrid_v1/<LIST>.txt) where HandLandmarker finds a hand, crops a
square around the largest hand in the 640x480 frame (cutout.to_640x480, the frame every model mask is read in) and
writes one binary mask per entry of CANDIDATES, plus OUT_DIR/pick.html. Open pick.html in a browser, press a number
for the right candidate (0 when none is right), and save the choices as JSON.

No segmentation network makes a candidate. HandLandmarker only places the crop and the seeds, so the ground truth
does not grade a model with its own output. A person accepts or rejects every mask.

  A_*  Lab colour distance to the crop border (the border is taken as background; k-means of its colours), cut at
       Otsu's threshold times a factor. Keeps only connected regions that touch a finger core or the palm, and fills
       holes that do not reach the border.
  B_*  GrabCut seeded with the finger cores and palm polygon as hand, the crop border as background. B_*_gaps also
       seeds background between spread, extended fingers.

Every candidate starts from the same OpenCV random seed (k-means and GrabCut draw from it), so adding or removing a
candidate leaves the other masks byte-identical and earlier choices stay valid.

finalize: replaces the masks in GT_DIR with each picked mask as GT_DIR/<id>.png and writes GT_DIR/index.json with the crop box (640x480 frame),
the landmarks, and the picked candidate. The border of a crop is background by construction, so a hand in front of
the body gets a black body; score the ground truth only near the hand (the landmarks give that region).
"""
import argparse
import json
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

from cutout import SIZE, to_640x480
from finger_core import CORE_RADIUS, cores, from_landmarks, landmarker

DATA = Path("data/hagrid_v1")
LISTS = ["peace_300", "palm_300"]
CROP_SCALE = 1.6
BORDER = 3
PALM = (0, 1, 5, 9, 13, 17)
GAP_FINGERS = (6, 10, 14, 18)


def crop_square(points):
    (x0, y0), (x1, y1) = points.min(0), points.max(0)
    side = min(round(max(x1 - x0, y1 - y0) * CROP_SCALE), *SIZE[::-1])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(np.clip(round(cx - side / 2), 0, SIZE[0] - side))
    top = int(np.clip(round(cy - side / 2), 0, SIZE[1] - side))
    return left, top, left + side, top + side


def border_band(shape):
    band = np.ones(shape, bool)
    band[BORDER:-BORDER, BORDER:-BORDER] = False
    return band


def seeds(hand, landmarks, box, radius_scale):
    """Finger cores and the palm polygon in crop pixels: the pixels certain to be hand."""
    x0, y0, x1, y1 = box
    fg = np.zeros(SIZE[::-1], np.uint8)
    for _, _, _, core in cores(replace(hand, scale_px=hand.scale_px * radius_scale / CORE_RADIUS)):
        fg[core] = 1
    cv2.fillConvexPoly(fg, cv2.convexHull(landmarks[list(PALM)].round().astype(np.int32)), 1)
    return fg[y0:y1, x0:x1].astype(bool)


def color_otsu(crop, sure, hull, gaps, factor):
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = lab[border_band(lab.shape[:2])]
    k = min(3, len(border))
    _, _, centers = cv2.kmeans(border, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                               cv2.KMEANS_PP_CENTERS)
    dist = np.linalg.norm(lab[:, :, None, :] - centers[None, None], axis=-1).min(-1)
    scaled = np.uint8(np.clip(dist / max(dist.max(), 1e-6) * 255, 0, 255))
    otsu, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = scaled > otsu * factor
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    keep = np.unique(labels[mask & sure])
    return fill_holes(np.isin(labels, keep[keep > 0]))


def fill_holes(mask):
    """Background not connected to the crop border is a hole in the hand. A gap between fingers opens to the border."""
    _, labels = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
    outside = np.unique(labels[border_band(mask.shape) & ~mask])
    return mask | ~np.isin(labels, outside)


def grabcut(crop, sure, hull, gaps, hull_probable, gap_seeds=False):
    m = np.full(crop.shape[:2], cv2.GC_PR_BGD, np.uint8)
    if hull_probable:
        m[hull] = cv2.GC_PR_FGD
    m[border_band(m.shape)] = cv2.GC_BGD
    if gap_seeds:
        m[gaps] = cv2.GC_BGD
    m[sure] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), m, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    return (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)


CANDIDATES = {
    "A_otsu_x0.7": (0.06, partial(color_otsu, factor=0.7)),
    "A_otsu": (0.06, partial(color_otsu, factor=1.0)),
    "A_otsu_x1.4": (0.06, partial(color_otsu, factor=1.4)),
    "B_core0.03": (0.03, partial(grabcut, hull_probable=False)),
    "B_core0.06": (0.06, partial(grabcut, hull_probable=False)),
    "B_core0.06_hull": (0.06, partial(grabcut, hull_probable=True)),
    "B_core0.06_gaps": (0.06, partial(grabcut, hull_probable=False, gap_seeds=True)),
}


def finger_gaps(landmarks, box, scale_px):
    """Background seeds between two extended, spread neighbouring fingers: from the midpoint of the tips to the midpoint
    of the DIP joints. A finger is extended when its tip lies farther from the wrist than its PIP joint."""
    x0, y0, x1, y1 = box
    m = np.zeros(SIZE[::-1], np.uint8)
    wrist = landmarks[0]
    extended = {f: np.linalg.norm(landmarks[f + 2] - wrist) > np.linalg.norm(landmarks[f] - wrist) for f in GAP_FINGERS}
    for a, b in zip(GAP_FINGERS, GAP_FINGERS[1:]):
        tip_a, tip_b = landmarks[a + 2], landmarks[b + 2]
        if not (extended[a] and extended[b]) or np.linalg.norm(tip_a - tip_b) < 4 * CORE_RADIUS * scale_px:
            continue
        start = tuple(np.round((tip_a + tip_b) / 2).astype(int))
        end = tuple(np.round((landmarks[a + 1] + landmarks[b + 1]) / 2).astype(int))
        cv2.line(m, start, end, 1, max(1, round(0.03 * scale_px)))
    return m[y0:y1, x0:x1].astype(bool)


def hand_hull(landmarks, box, scale_px):
    x0, y0, x1, y1 = box
    m = np.zeros(SIZE[::-1], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(landmarks.round().astype(np.int32)), 1)
    r = max(1, round(0.15 * scale_px))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return m[y0:y1, x0:x1].astype(bool)


def masks_for(crop, hand, landmarks, box):
    hull = hand_hull(landmarks, box, hand.scale_px)
    gaps = finger_gaps(landmarks, box, hand.scale_px)
    out = {}
    for key, (radius, fn) in CANDIDATES.items():
        cv2.setRNGSeed(0)
        out[key] = fn(crop, seeds(hand, landmarks, box, radius), hull, gaps)
    return out


def preview(crop, mask):
    """Hand pixels as they are, everything else magenta, so a missing finger or a filled gap stands out."""
    shown = np.where(mask[..., None], crop, (crop * 0.25 + np.array([255, 0, 255]) * 0.75).astype(np.uint8))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    shown = np.ascontiguousarray(shown)
    cv2.drawContours(shown, contours, -1, (0, 255, 0), 1)
    return shown


def build(out_dir, lists, per_list):
    detector = landmarker()
    crops = []
    for name in lists:
        taken = 0
        for rel in (DATA / f"{name}.txt").read_text().split():
            if taken == per_list:
                break
            frame = np.array(to_640x480(Image.open(DATA / rel).convert("RGB")))
            found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)).hand_landmarks
            if not found:
                continue
            hands = [(from_landmarks(lm), np.array([(q.x * SIZE[0], q.y * SIZE[1]) for q in lm])) for lm in found]
            hand, landmarks = max(hands, key=lambda h: h[0].scale_px)
            box = crop_square(landmarks)
            x0, y0, x1, y1 = box
            crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
            cid = Path(rel).stem
            d = out_dir / "crops" / cid
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(d / "image.png")
            for key, mask in masks_for(crop, hand, landmarks, box).items():
                Image.fromarray(np.uint8(mask) * 255).save(d / f"{key}.png")
                Image.fromarray(preview(crop, mask)).save(d / f"{key}.preview.png")
            crops.append({"id": cid, "list": name, "image": rel, "box": list(box),
                          "landmarks": landmarks.round(2).tolist(), "candidates": list(CANDIDATES)})
            taken += 1
        print(f"{name}: {taken} crops")
    (out_dir / "candidates.json").write_text(json.dumps({"frame": list(SIZE), "crops": crops}, indent=1))
    page = (Path(__file__).parent / "hand_gt_pick.html").read_text()
    (out_dir / "pick.html").write_text(page.replace("/*CROPS*/[]", json.dumps(crops).replace("</", "<\\/")))
    print(f"{len(crops)} crops -> {out_dir / 'pick.html'}")


def finalize(out_dir, choices_path, gt_dir):
    crops = {c["id"]: c for c in json.loads((out_dir / "candidates.json").read_text())["crops"]}
    choices = json.loads(choices_path.read_text())
    unknown = [(cid, key) for cid, key in choices.items()
               if cid not in crops or (key is not None and key not in crops[cid]["candidates"])]
    if unknown:
        raise SystemExit(f"choices name crops or candidates that candidates.json lacks: {unknown[:5]}")
    gt_dir.mkdir(parents=True, exist_ok=True)
    for old in gt_dir.glob("*.png"):
        old.unlink()
    index = []
    for cid, key in sorted(choices.items()):
        if key is None:
            continue
        shutil.copyfile(out_dir / "crops" / cid / f"{key}.png", gt_dir / f"{cid}.png")
        c = crops[cid]
        index.append({"id": cid, "list": c["list"], "image": c["image"], "box": c["box"],
                      "landmarks": c["landmarks"], "picked": key})
    (gt_dir / "index.json").write_text(json.dumps({"frame": list(SIZE), "masks": index}, indent=1))
    rejected = sum(v is None for v in choices.values())
    print(f"{len(index)} accepted, {rejected} rejected, {len(crops) - len(choices)} not reviewed -> {gt_dir}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out_dir", type=Path)
    b.add_argument("lists", nargs="*", default=LISTS)
    b.add_argument("--per-list", type=int, default=50)
    f = sub.add_parser("finalize")
    f.add_argument("out_dir", type=Path)
    f.add_argument("choices", type=Path)
    f.add_argument("gt_dir", type=Path)
    args = p.parse_args()
    if args.cmd == "build":
        build(args.out_dir, args.lists, args.per_list)
    else:
        finalize(args.out_dir, args.choices, args.gt_dir)


if __name__ == "__main__":
    main()
