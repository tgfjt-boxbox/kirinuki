"""Score person segmenters around the hands on EasyPortrait test images: other people and rooms than the green-screen
videos (#217).

usage: .venv/bin/python bench/eval_ep_hand.py SAMPLE_DIR OUT_JSON [--models a,b,...]
SAMPLE_DIR holds ids.txt, images/<id>.jpg and test/<id>.png (EasyPortrait: every class > 0 is person, hands included).
Only images where HandLandmarker finds a hand count. The hand region is eval_greenscreen.hand_region (landmark box grown
by HAND_MARGIN x wrist-to-middle-MCP). Per image, with the prediction cut at 0.5:
  hand_iou      person IoU inside the hand region
  spill         share of the background inside the hand region that the model calls person
  finger_kept   eval_greenscreen's share of visible finger cores kept, over the image's visible cores. Finger cores
                live on finger_core's SIZE canvas, so the mask and the prediction are resized to it for this one
An image is "near" when the hand region covers at least NEAR of it. The printed table gives each model's mean over
images, and for every model after the first the paired difference from the first with its standard error over images
and the count of images where it is higher and lower.
"""
import argparse
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

from eval_greenscreen import KEPT, STUDENT, hand_region, visible_cores
from eval_person_iou import MODELS, segmenter
from finger_core import SIZE, landmarker

NEAR = 0.1
METRICS = ["hand_iou", "spill", "finger_kept"]
DEFAULT_MODELS = "selfie_segmenter,selfie_multiclass_256x256,sg_ft_e8_cos1e3_hard_e8z_s0,sg_gs_s0,sg_gs_s1,sg_gs_s2"


def on_canvas(mask):
    return np.asarray(Image.fromarray(mask).resize(SIZE, Image.NEAREST))


def image_stats(pred, gt, region, fingers):
    bg = region & ~gt
    return {"hand_iou": (pred & gt & region).sum() / ((pred | gt) & region).sum(),
            "spill": (pred & bg).sum() / bg.sum() if bg.any() else None,
            "finger_kept": float(np.mean([on_canvas(pred)[c].mean() >= KEPT for c in fingers])) if fingers else None}


def paired(rows, base, name, key):
    d = np.array([r[name][key] - r[base][key] for r in rows if r[base][key] is not None])
    return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "higher": int((d > 0).sum()), "lower": int((d < 0).sum()), "images": len(d)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", default=DEFAULT_MODELS)
    args = p.parse_args()
    names = args.models.split(",")
    segs = {name: segmenter(name) for name in names}
    detector = landmarker()
    rows = []
    for i in (args.root / "ids.txt").read_text().split():
        rgb = np.array(Image.open(args.root / "images" / f"{i}.jpg").convert("RGB"))
        gt = np.array(Image.open(args.root / "test" / f"{i}.png")) > 0
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hands = detector.detect(image).hand_landmarks
        if not hands:
            continue
        region = hand_region(hands, gt.shape)
        fingers = list(visible_cores(hands, on_canvas(gt).astype(np.float32)))
        row = {"id": i, "region_share": float(region.mean())}
        for name in names:
            conf = np.squeeze(MODELS.get(name, STUDENT)([m.numpy_view() for m in segs[name].segment(image).confidence_masks]))
            row[name] = {k: None if v is None else float(v) for k, v in image_stats(conf >= 0.5, gt, region, fingers).items()}
        rows.append(row)
    summary = {}
    for subset, sel in (("all", rows), ("near", [r for r in rows if r["region_share"] >= NEAR])):
        for name in names:
            summary.setdefault(subset, {})[name] = {
                "images": len(sel),
                **{k: float(np.mean([v for r in sel if (v := r[name][k]) is not None])) for k in METRICS},
                **({f"diff_{k}": paired(sel, names[0], name, k) for k in METRICS} if name != names[0] else {}),
            }
    args.out.write_text(json.dumps({"summary": summary, "images": rows}, indent=1))
    print("| subset | model | images | " + " | ".join(METRICS) + " | " +
          " | ".join(f"diff {k} vs {names[0]}" for k in METRICS) + " |")
    print("| --- " * (3 + 2 * len(METRICS)) + "|")
    for subset, models in summary.items():
        for name, m in models.items():
            diffs = [m.get(f"diff_{k}") for k in METRICS]
            cells = ["-" if d is None else f"{d['mean']:+.4f} ± {d['se']:.4f} ({d['higher']}↑ {d['lower']}↓)" for d in diffs]
            print(f"| {subset} | {name} | {m['images']} | " + " | ".join(f"{m[k]:.4f}" for k in METRICS) + " | " +
                  " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
