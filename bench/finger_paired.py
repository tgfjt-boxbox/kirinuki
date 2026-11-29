"""Compare finger survival of several mask folders on one HaGRID v1 list, finger by finger.

usage: PYTHONPATH=bench .venv/bin/python bench/finger_paired.py LIST NAME=MASK_DIR NAME=MASK_DIR... [--json OUT]
LIST is a name in data/hagrid_v1 (peace_300, select_peace_300, ...). Each MASK_DIR holds <stem>.png masks as
litert_masks.html writes them. Every model is scored on the same HandLandmarker fingers, so each pair of models gets
the paired difference with its image-clustered standard error (bench/compare.py).
"""
import argparse
import itertools
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

from compare import clustered_paired_se
from cutout import SIZE, to_640x480
from finger_core import KEPT, THRESHOLD, cores, from_landmarks, landmarker

HAGRID = Path(__file__).resolve().parents[1] / "data" / "hagrid_v1"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("list")
    p.add_argument("masks", nargs="+", help="NAME=MASK_DIR")
    p.add_argument("--json")
    args = p.parse_args()
    dirs = dict(m.split("=", 1) for m in args.masks)
    det = landmarker()
    keys, kept, no_hand = [], [], 0
    lines = (HAGRID / f"{args.list}.txt").read_text().split()
    for rel in lines:
        path = HAGRID / rel
        rgb = np.array(to_640x480(Image.open(path).convert("RGB")))
        hands = [from_landmarks(lm) for lm in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).hand_landmarks]
        if not hands:
            no_hand += 1
            continue
        masks = {k: np.asarray(Image.open(Path(d) / f"{path.stem}.png").convert("L").resize(SIZE, Image.BILINEAR)) / 255.0 >= THRESHOLD for k, d in dirs.items()}
        for h, hand in enumerate(hands):
            for f, (_, _, _, core) in enumerate(cores(hand)):
                if core.any():
                    keys.append((path.stem, h, f))
                    kept.append([masks[k][core].mean() >= KEPT for k in dirs])
    K = np.array(kept, float)
    names = list(dirs)
    survival = {k: K[:, j].mean() for j, k in enumerate(names)}
    print(f"{args.list}: {len(lines)} images, {no_hand} with no hand, {len(keys)} fingers")
    print("  " + "  ".join(f"{k} {v:.4f}" for k, v in survival.items()))
    pairs = []
    for (i, a), (j, b) in itertools.combinations(enumerate(names), 2):
        d = K[:, j] - K[:, i]
        pairs.append({"a": a, "b": b, "diff": d.mean(), "se": clustered_paired_se(keys, d), "gained": int((d > 0).sum()), "lost": int((d < 0).sum())})
        print(f"  {b}-{a} {d.mean():+.4f} se {pairs[-1]['se']:.4f} gained {pairs[-1]['gained']} lost {pairs[-1]['lost']}")
    if args.json:
        Path(args.json).write_text(json.dumps({"list": args.list, "images": len(lines), "no_hand": no_hand, "fingers": len(keys), "survival": survival, "pairs": pairs}, indent=1) + "\n")


if __name__ == "__main__":
    main()
