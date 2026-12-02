"""EasyPortrait person-mask errors per model, overall and per ground-truth tag (#126).

usage (from kirinuki/): .venv/bin/python -I bench/ep_tags.py [--ids data/easyportrait/ids_head1500.txt] [--json OUT.json] NAME=DIR...
Each DIR holds <id>.png person probabilities. Prints FP, FN (share of all pixels) and mean image IoU per model, then
each later NAME minus the first NAME with its standard error over images; then the same table for each tag label.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

R = Path("data/easyportrait")


def area(gt):
    a = gt.mean()
    return "<35%" if a < 0.35 else "35-50%" if a < 0.5 else ">=50%"


def side(gt):
    return "cut_by_side" if gt[:, 0].any() or gt[:, -1].any() else "inside"


# The bottom edge is not a tag: 87% of the EP head-1500 people touch it.
TAGS = {"area": (["<35%", "35-50%", ">=50%"], area), "side": (["inside", "cut_by_side"], side)}
METRICS = (("IoU", "iou", 1), ("FN", "fn", 100), ("FP", "fp", 100))


def score(ids, dirs):
    v = {k: np.zeros((len(dirs), len(ids))) for k in ("iou", "fp", "fn")}
    tags = {t: [] for t in TAGS}
    for j, i in enumerate(ids):
        gt = np.array(Image.open(R / "test" / f"{i}.png")) > 0
        for t, (_, f) in TAGS.items():
            tags[t].append(f(gt))
        for m, d in enumerate(dirs):
            p = np.asarray(Image.open(Path(d) / f"{i}.png").convert("L").resize(gt.shape[::-1], Image.BILINEAR)) / 255.0 >= 0.5
            v["iou"][m, j] = (p & gt).sum() / (p | gt).sum()
            v["fp"][m, j] = (p & ~gt).sum() / gt.size
            v["fn"][m, j] = (~p & gt).sum() / gt.size
    return v, {t: np.array(l) for t, l in tags.items()}


def table(names, v, sel):
    print(f"{sel.sum()} images")
    for m, k in enumerate(names):
        print(f"{k}\tFP {v['fp'][m, sel].mean() * 100:.3f}%\tFN {v['fn'][m, sel].mean() * 100:.3f}%\tmean image IoU {v['iou'][m, sel].mean():.5f}")
    for m in range(1, len(names)):
        for label, key, s in METRICS:
            d = v[key][m, sel] - v[key][0, sel]
            print(f"{names[m]} - {names[0]}: {label} {d.mean() * s:+.5f} se {d.std(ddof=1) / np.sqrt(len(d)) * s:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=R / "ids_head1500.txt", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("models", nargs="+", metavar="NAME=DIR")
    a = ap.parse_args()
    names, dirs = zip(*(s.split("=", 1) for s in a.models))
    ids = a.ids.read_text().split()
    v, tags = score(ids, dirs)
    table(names, v, np.ones(len(ids), bool))
    for t, (labels, _) in TAGS.items():
        for label in labels:
            print(f"\n## {t} = {label}")
            table(names, v, tags[t] == label)
    if a.json:
        a.json.write_text(json.dumps({
            "ids": ids, "models": dict(zip(names, dirs)),
            "tags": {t: l.tolist() for t, l in tags.items()},
            "values": {k: {n: x[m].tolist() for m, n in enumerate(names)} for k, x in v.items()},
        }))


if __name__ == "__main__":
    main()
