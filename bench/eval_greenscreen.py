"""Score person segmenters against the green-screen alpha written by greenscreen_gt.py, per video.

usage: .venv/bin/python bench/eval_greenscreen.py GT_DIR OUT_JSON [--every N] [--split train|eval] [--models a,b]
       [--masks NAME=DIR ...]
For each model and video it reports, pooled over the video's frames:
  iou        person IoU with both the prediction and the alpha cut at 0.5
  boundary_f Boundary F of those two masks (eval_person_iou.boundary_f)
  mae        mean |confidence - alpha|, the confidence used directly as alpha
  edge_mae   the same mean inside a band of EDGE_BAND px around the ground-truth outline, where the stair-steps of an
             upscaled 256x256 mask and lost fingers show up
  hand_iou, hand_edge_mae
             iou and edge_mae restricted to the hand boxes: the HandLandmarker landmarks' bounding box grown by
             HAND_MARGIN x the wrist-to-middle-MCP distance on each side
  finger_kept
             share of visible finger cores (finger_core.cores) where at least KEPT of the core is >= 0.5. A core is
             visible when the ground-truth alpha averages >= VISIBLE over it, so cores the detector misplaced, or
             fingers hidden behind something, do not count against the model. Cores live on finger_core's 640x480
             canvas, so at another size the alpha and the prediction are resized to it for this one
The per-video counts frames, hand_frames (frames with at least one hand) and fingers are reported with the numbers.
The model name ORACLE is the ground-truth alpha shrunk to 256x256 and stretched back with bilinear filtering: a guide to
the stair-step floor of a bilinearly upscaled 256x256 output (#220). It is not a strict bound, since a better 256x256
image exists and MediaPipe's upscaling may differ from PIL's.
Any other model name outside eval_person_iou.MODELS is read as models/<name>.tflite with the selfie_segmenter output, as
train/tflite_export.py writes a fine-tuned run.
--masks NAME=DIR, repeatable, adds a model NAME whose confidence for a frame is DIR/<id>.png, an 8-bit grayscale PNG of
person confidence x 255 at the frame's size. The Python MediaPipe path above runs on the CPU and returns masks shifted
about 2 px right and 1-2 px down at 1440x1080; the browser's GPU delegate stays within 1 px (#224); masks written by
bench/browser/greenscreen_masks.html score the browser output as deployed.
Prints a markdown table and writes everything to OUT_JSON.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

from eval_person_iou import MODELS, boundary, boundary_f, dilate, segmenter
from finger_core import SIZE, cores, from_landmarks, landmarker

EDGE_BAND = 6
HAND_MARGIN = 0.5
VISIBLE = 0.9
KEPT = 0.5
DEFAULT_MODELS = "selfie_segmenter,selfie_multiclass_256x256"
STUDENT = MODELS["selfie_segmenter"]
ORACLE = "oracle_256"


def oracle(alpha):
    h, w = alpha.shape
    return np.asarray(Image.fromarray(alpha).resize((256, 256), Image.BILINEAR).resize((w, h), Image.BILINEAR))


def mediapipe(name):
    seg, person = segmenter(name), MODELS.get(name, STUDENT)
    return lambda row, image, alpha: np.squeeze(person([m.numpy_view() for m in seg.segment(image).confidence_masks]))


def saved(mask_dir):
    def read(row, image, alpha):
        return np.asarray(Image.open(mask_dir / f"{row['id']}.png").convert("L"), dtype=np.float32) / 255
    return read


def name_dir(arg):
    name, _, mask_dir = arg.partition("=")
    if not name or not mask_dir:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR, got {arg!r}")
    return name, Path(mask_dir)


def rows(gt_dir, every, split):
    lines = (gt_dir / "index.tsv").read_text().splitlines()
    header = lines[0].split("\t")
    for line in lines[1:]:
        row = dict(zip(header, line.split("\t")))
        if int(row["frame"]) % every == 0 and split in (None, row["split"]):
            yield row


def hand_region(hand_landmarks, shape):
    region = np.zeros(shape, bool)
    h, w = shape
    for landmarks in hand_landmarks:
        xs = np.array([q.x * w for q in landmarks])
        ys = np.array([q.y * h for q in landmarks])
        m = HAND_MARGIN * np.hypot(xs[0] - xs[9], ys[0] - ys[9])
        x0, x1 = int(max(0, xs.min() - m)), int(min(w, np.ceil(xs.max() + m)))
        y0, y1 = int(max(0, ys.min() - m)), int(min(h, np.ceil(ys.max() + m)))
        region[y0:y1, x0:x1] = True
    return region


def on_canvas(mask):
    if mask.shape == SIZE[::-1]:
        return mask
    return np.asarray(Image.fromarray(mask).resize(SIZE, Image.NEAREST if mask.dtype == bool else Image.BILINEAR))


def visible_cores(hand_landmarks, alpha):
    alpha = on_canvas(alpha)
    for landmarks in hand_landmarks:
        for _, _, _, core in cores(from_landmarks(landmarks)):
            if core.any() and alpha[core].mean() >= VISIBLE:
                yield core


def frame_stats(conf, alpha, gt, band, region, fingers):
    pred = conf >= 0.5
    err = np.abs(conf - alpha)
    hand_band = band & region
    stats = {
        "inter": (pred & gt).sum(), "union": (pred | gt).sum(), "bf": boundary_f(pred, gt),
        "err": err.sum(), "px": err.size, "edge_err": err[band].sum(), "edge_px": band.sum(),
        "hand_inter": (pred & gt & region).sum(), "hand_union": ((pred | gt) & region).sum(),
        "hand_edge_err": err[hand_band].sum(), "hand_edge_px": hand_band.sum(),
        "fingers": len(fingers), "kept": sum(on_canvas(pred)[core].mean() >= KEPT for core in fingers),
        "frames": 1, "hand_frames": int(region.any()),
    }
    return {k: float(v) for k, v in stats.items()}


def summary(a):
    def ratio(num, den):
        return float(a[num] / a[den]) if a[den] else None

    return {
        "frames": int(a["frames"]), "hand_frames": int(a["hand_frames"]), "fingers": int(a["fingers"]),
        "iou": ratio("inter", "union"), "boundary_f": ratio("bf", "frames"),
        "mae": ratio("err", "px"), "edge_mae": ratio("edge_err", "edge_px"),
        "hand_iou": ratio("hand_inter", "hand_union"), "hand_edge_mae": ratio("hand_edge_err", "hand_edge_px"),
        "finger_kept": ratio("kept", "fingers"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gt_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--split", choices=["train", "eval"])
    p.add_argument("--models", default=DEFAULT_MODELS)
    p.add_argument("--masks", type=name_dir, action="append", default=[])
    args = p.parse_args()
    sources = {name: (lambda row, image, alpha: oracle(alpha)) if name == ORACLE else mediapipe(name)
               for name in args.models.split(",")}
    sources.update({name: saved(mask_dir) for name, mask_dir in args.masks})
    detector = landmarker()
    acc = defaultdict(lambda: defaultdict(float))
    for row in rows(args.gt_dir, args.every, args.split):
        rgb = np.array(Image.open(args.gt_dir / "frames" / f"{row['id']}.jpg").convert("RGB"))
        alpha = np.asarray(Image.open(args.gt_dir / "alpha" / f"{row['id']}.png"), dtype=np.float32) / 255
        gt = alpha >= 0.5
        band = dilate(boundary(gt), EDGE_BAND)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hands = detector.detect(image).hand_landmarks
        region = hand_region(hands, gt.shape)
        fingers = list(visible_cores(hands, alpha))
        for name, confidence in sources.items():
            conf = confidence(row, image, alpha)
            for k, v in frame_stats(conf, alpha, gt, band, region, fingers).items():
                acc[(name, row["video"])][k] += v
                acc[(name, "all")][k] += v
    result = {}
    for (name, video), a in sorted(acc.items()):
        result.setdefault(name, {})[video] = summary(a)
    args.out.write_text(json.dumps(result, indent=1))
    cols = ["iou", "boundary_f", "mae", "edge_mae", "hand_iou", "hand_edge_mae", "finger_kept"]
    print("| model | video | frames | hand frames | fingers | " + " | ".join(cols) + " |")
    print("| --- " * (5 + len(cols)) + "|")
    for name, videos in result.items():
        for video, m in videos.items():
            vals = " | ".join("-" if m[c] is None else f"{m[c]:.4f}" for c in cols)
            print(f"| {name} | {video} | {m['frames']} | {m['hand_frames']} | {m['fingers']} | {vals} |")


if __name__ == "__main__":
    main()
