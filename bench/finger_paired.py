"""Compare finger survival of several mask folders on HaGRID v1 lists, finger by finger.

usage: PYTHONPATH=bench .venv/bin/python bench/finger_paired.py LIST[,LIST...] NAME=MASK_DIR NAME=MASK_DIR... [--json OUT]
LIST is a name in data/hagrid_v1 (peace_300, select_peace_300, ...), or `shapes` for the six hand-shape lists of the
goal-1 report. Each MASK_DIR holds <stem>.png masks as litert_masks.html writes them; `{list}` in it is replaced by
each list name. Every model is scored on the same HandLandmarker fingers, so each pair of models gets the paired
difference with its image-clustered standard error (bench/compare.py). With more than one list, a markdown table of
survival per list follows, each model after the first with its paired difference from the first.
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
SHAPES = ["peace_300", "palm_300", "one_100", "two_up_100", "ok_100", "rock_100"]


def score(det, list_name, dirs):
    keys, kept, no_hand = [], [], 0
    lines = (HAGRID / f"{list_name}.txt").read_text().split()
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
    pairs = []
    for (i, a), (j, b) in itertools.combinations(enumerate(names), 2):
        d = K[:, j] - K[:, i]
        pairs.append({"a": a, "b": b, "diff": d.mean(), "se": clustered_paired_se(keys, d), "gained": int((d > 0).sum()), "lost": int((d < 0).sum())})
    return {"list": list_name, "images": len(lines), "no_hand": no_hand, "fingers": len(keys), "survival": {k: K[:, j].mean() for j, k in enumerate(names)}, "pairs": pairs}


def table(results, names):
    rows = ["| list | fingers | " + " | ".join(names) + " |", "| --- | --- |" + " --- |" * len(names)]
    for r in results:
        vs_first = {p["b"]: p for p in r["pairs"] if p["a"] == names[0]}
        cells = [f"{r['survival'][names[0]]:.4f}"]
        cells += [f"{r['survival'][k]:.4f} ({vs_first[k]['diff']:+.4f} ± {vs_first[k]['se']:.4f})" for k in names[1:]]
        rows.append(f"| {r['list']} | {r['fingers']} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("lists", help="comma-separated list names, or `shapes`")
    p.add_argument("masks", nargs="+", help="NAME=MASK_DIR, `{list}` is replaced by the list name")
    p.add_argument("--json")
    args = p.parse_args()
    lists = SHAPES if args.lists == "shapes" else args.lists.split(",")
    templates = dict(m.split("=", 1) for m in args.masks)
    names = list(templates)
    det = landmarker()
    results = []
    for list_name in lists:
        r = score(det, list_name, {k: t.format(list=list_name) for k, t in templates.items()})
        results.append(r)
        print(f"{list_name}: {r['images']} images, {r['no_hand']} with no hand, {r['fingers']} fingers")
        print("  " + "  ".join(f"{k} {v:.4f}" for k, v in r["survival"].items()))
        for q in r["pairs"]:
            print(f"  {q['b']}-{q['a']} {q['diff']:+.4f} se {q['se']:.4f} gained {q['gained']} lost {q['lost']}")
    if len(results) > 1:
        print(table(results, names))
    if args.json:
        Path(args.json).write_text(json.dumps(results[0] if len(results) == 1 else results, indent=1) + "\n")


if __name__ == "__main__":
    main()
