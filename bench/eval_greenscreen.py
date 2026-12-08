"""Score person segmenters against the green-screen alpha written by greenscreen_gt.py, per video.

usage: .venv/bin/python bench/eval_greenscreen.py GT_DIR OUT_JSON [--every N] [--split train|eval] [--models a,b]
For each model and video it reports, pooled over the video's frames:
  iou        person IoU with both the prediction and the alpha cut at 0.5
  boundary_f Boundary F of those two masks (eval_person_iou.boundary_f)
  mae        mean |confidence - alpha|, the confidence used directly as alpha
  edge_mae   the same mean inside a band of EDGE_BAND px around the ground-truth outline, where the stair-steps of an
             upscaled 256x256 mask and lost fingers show up
Prints a markdown table and writes the numbers, with the frame count, to OUT_JSON.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

from eval_person_iou import MODELS, boundary, boundary_f, dilate, segmenter

EDGE_BAND = 6
DEFAULT_MODELS = "selfie_segmenter,selfie_multiclass_256x256"


def rows(gt_dir, every, split):
    lines = (gt_dir / "index.tsv").read_text().splitlines()
    header = lines[0].split("\t")
    for line in lines[1:]:
        row = dict(zip(header, line.split("\t")))
        if int(row["frame"]) % every == 0 and split in (None, row["split"]):
            yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gt_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--split", choices=["train", "eval"])
    p.add_argument("--models", default=DEFAULT_MODELS)
    args = p.parse_args()
    names = args.models.split(",")
    segs = {name: segmenter(name) for name in names}
    acc = defaultdict(lambda: defaultdict(float))
    for row in rows(args.gt_dir, args.every, args.split):
        rgb = np.array(Image.open(args.gt_dir / "frames" / f"{row['id']}.jpg").convert("RGB"))
        alpha = np.asarray(Image.open(args.gt_dir / "alpha" / f"{row['id']}.png"), dtype=np.float32) / 255
        gt = alpha >= 0.5
        band = dilate(boundary(gt), EDGE_BAND)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        for name in names:
            conf = np.squeeze(MODELS[name]([m.numpy_view() for m in segs[name].segment(image).confidence_masks]))
            pred = conf >= 0.5
            err = np.abs(conf - alpha)
            for key in (row["video"], "all"):
                a = acc[(name, key)]
                a["inter"] += float((pred & gt).sum())
                a["union"] += float((pred | gt).sum())
                a["bf"] += boundary_f(pred, gt)
                a["err"] += float(err.sum())
                a["px"] += err.size
                a["edge_err"] += float(err[band].sum())
                a["edge_px"] += float(band.sum())
                a["frames"] += 1
    result = {}
    for (name, video), a in sorted(acc.items()):
        result.setdefault(name, {})[video] = {
            "frames": int(a["frames"]),
            "iou": a["inter"] / a["union"],
            "boundary_f": a["bf"] / a["frames"],
            "mae": a["err"] / a["px"],
            "edge_mae": a["edge_err"] / a["edge_px"],
        }
    args.out.write_text(json.dumps(result, indent=1))
    print("| model | video | frames | IoU | Boundary F | MAE | edge MAE |\n| --- | --- | --- | --- | --- | --- | --- |")
    for name, videos in result.items():
        for video, m in videos.items():
            print(f"| {name} | {video} | {m['frames']} | {m['iou']:.4f} | {m['boundary_f']:.4f} | "
                  f"{m['mae']:.4f} | {m['edge_mae']:.4f} |")


if __name__ == "__main__":
    main()
