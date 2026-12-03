"""Hand-outline ground truth that a person picks instead of draws (#112, #118).

usage:
  .venv/bin/python bench/hand_gt_candidates.py build OUT_DIR [--per-list N] [--previous DIR CHOICES.json]... [LIST[:N]...]
  .venv/bin/python bench/hand_gt_candidates.py finalize OUT_DIR CHOICES.json GT_DIR

build: for the first N images of each LIST (data/hagrid_v1/<LIST>.txt; N is --per-list, or the N of LIST:N) where
HandLandmarker finds a hand, crops a square around the largest hand in the 640x480 frame (cutout.to_640x480, the
frame every model mask is read in) and writes one binary mask per entry of CANDIDATES, plus OUT_DIR/pick.html. Open
pick.html in a browser, press a number for the right candidate (0 when none is right), and save the choices as JSON.

build skips an image when a Haar face box (OpenCV's bundled cascades, not a segmentation network) overlaps the
landmark box of the hand: the face skin behind the hand ends up in every candidate. --previous repeats, one per
earlier batch. build skips the crops picked in any of them, and keeps a crop rejected there only when one of its
candidates now differs by CHANGED_MIN of the crop area from the same candidate in the latest batch (in command-line
order) that rejected it. Unchanged candidates would get the same 0.

No segmentation network makes a candidate. HandLandmarker only places the crop and the seeds, so the ground truth
does not grade a model with its own output. A person accepts or rejects every mask.

  B_*  GrabCut seeded with the finger cores, the palm polygon, and the forearm as hand, the crop border as
       background. The forearm seed runs from the wrist, away from the middle-finger base, to the crop edge, so a
       candidate does not stop at the wrist. B_*_gaps also seeds background between spread, extended fingers.

Batch 1 (#112) also had A_* candidates (Lab colour distance to the border, cut at Otsu's threshold) and no forearm
seed. A person accepted none of the A_* masks, and rejected many B_* masks for stopping at the wrist.

Every candidate starts from the same OpenCV random seed (k-means and GrabCut draw from it), so adding or removing a
candidate leaves the other masks byte-identical and earlier choices stay valid.

finalize: writes each picked mask as GT_DIR/<id>.png and records in GT_DIR/index.json the crop box (640x480 frame),
the landmarks, and the picked candidate. Crops that CHOICES.json does not name keep their masks and entries, so each
batch adds to the ground truth of earlier batches. The border of a crop is background by construction, so a hand in front of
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
CHANGED_MIN = 0.02
FACE_CASCADES = ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml")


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
    wrist = landmarks[0]
    away = (wrist - landmarks[9]) / max(np.linalg.norm(wrist - landmarks[9]), 1e-6)
    edge = wrist + away * 2 * (x1 - x0)
    cv2.line(fg, tuple(np.round(wrist).astype(int)), tuple(np.round(edge).astype(int)), 1,
             max(1, 2 * round(radius_scale * hand.scale_px)))
    return fg[y0:y1, x0:x1].astype(bool)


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
    "B_core0.03_arm": (0.03, partial(grabcut, hull_probable=False)),
    "B_core0.06_arm": (0.06, partial(grabcut, hull_probable=False)),
    "B_core0.06_hull_arm": (0.06, partial(grabcut, hull_probable=True)),
    "B_core0.06_gaps_arm": (0.06, partial(grabcut, hull_probable=False, gap_seeds=True)),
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


def faces(frame):
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
    found = []
    for name in FACE_CASCADES:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        for flipped in (False, True):
            img = gray[:, ::-1] if flipped else gray
            for x, y, w, h in cascade.detectMultiScale(np.ascontiguousarray(img), 1.1, 5, minSize=(24, 24)):
                x = SIZE[0] - x - w if flipped else x
                found.append((x, y, x + w, y + h))
    return found


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def previous_batch(batches):
    """Crop id -> the mask directory of the latest batch that rejected it, for crops no batch picked; and the set of
    crops picked in any batch."""
    rejected, picked = {}, set()
    for prev_dir, choices_path in batches:
        for cid, key in json.loads(choices_path.read_text()).items():
            if key is None:
                rejected[cid] = prev_dir / "crops" / cid
            else:
                picked.add(cid)
    return {cid: d for cid, d in rejected.items() if cid not in picked}, picked


def changed(prev_crop_dir, masks):
    """Largest share of the crop where a candidate differs from the same candidate in the previous batch."""
    diffs = []
    for key in masks:
        # Batch 1 named the candidates without the _arm suffix that batch 2 added.
        olds = [p for name in (key, key.removesuffix("_arm")) if (p := prev_crop_dir / f"{name}.png").exists()]
        if olds:
            diffs.append(np.mean((np.array(Image.open(olds[0])) > 127) != masks[key]))
    return max(diffs, default=1.0)


def build(out_dir, lists, previous):
    detector = landmarker()
    rejected, picked = previous_batch(previous)
    crops = []
    skipped = {"picked before": 0, "face over hand": 0, "unchanged since rejected": 0}
    for name, count in lists:
        taken = 0
        for rel in (DATA / f"{name}.txt").read_text().split():
            if taken == count:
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
            if cid in picked:
                skipped["picked before"] += 1
                continue
            hand_box = (*landmarks.min(0), *landmarks.max(0))
            if any(overlaps(hand_box, f) for f in faces(frame)):
                skipped["face over hand"] += 1
                continue
            masks = masks_for(crop, hand, landmarks, box)
            if cid in rejected and changed(rejected[cid], masks) < CHANGED_MIN:
                skipped["unchanged since rejected"] += 1
                continue
            d = out_dir / "crops" / cid
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(d / "image.png")
            for key, mask in masks.items():
                Image.fromarray(np.uint8(mask) * 255).save(d / f"{key}.png")
                Image.fromarray(preview(crop, mask)).save(d / f"{key}.preview.png")
            crops.append({"id": cid, "list": name, "image": rel, "box": list(box),
                          "landmarks": landmarks.round(2).tolist(), "candidates": list(CANDIDATES)})
            taken += 1
        print(f"{name}: {taken} crops")
    print(f"skipped: {skipped}")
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
    index_path = gt_dir / "index.json"
    earlier = json.loads(index_path.read_text())["masks"] if index_path.exists() else []
    index = [m for m in earlier if m["id"] not in choices]
    for cid in choices:
        (gt_dir / f"{cid}.png").unlink(missing_ok=True)
    for cid, key in sorted(choices.items()):
        if key is None:
            continue
        shutil.copyfile(out_dir / "crops" / cid / f"{key}.png", gt_dir / f"{cid}.png")
        c = crops[cid]
        index.append({"id": cid, "list": c["list"], "image": c["image"], "box": c["box"],
                      "landmarks": c["landmarks"], "picked": key})
    index.sort(key=lambda m: m["id"])
    index_path.write_text(json.dumps({"frame": list(SIZE), "masks": index}, indent=1))
    accepted = sum(v is not None for v in choices.values())
    rejected = sum(v is None for v in choices.values())
    print(f"{accepted} accepted, {rejected} rejected, {len(crops) - len(choices)} not reviewed; "
          f"{len(index)} masks in {gt_dir}")


def list_count(arg):
    name, _, count = arg.partition(":")
    return name, int(count) if count else None


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out_dir", type=Path)
    b.add_argument("lists", nargs="*", type=list_count, default=[(name, None) for name in LISTS], metavar="LIST[:N]")
    b.add_argument("--per-list", type=int, default=25)
    b.add_argument("--previous", nargs=2, type=Path, action="append", default=[], metavar=("DIR", "CHOICES"))
    f = sub.add_parser("finalize")
    f.add_argument("out_dir", type=Path)
    f.add_argument("choices", type=Path)
    f.add_argument("gt_dir", type=Path)
    args = p.parse_args()
    if args.cmd == "build":
        lists = [(name, args.per_list if count is None else count) for name, count in args.lists]
        build(args.out_dir, lists, args.previous)
    else:
        finalize(args.out_dir, args.choices, args.gt_dir)


if __name__ == "__main__":
    main()
