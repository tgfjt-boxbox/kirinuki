"""Ways to combine the zoom's two passes, scored on EasyPortrait background errors and written out as HaGRID masks.

usage: .venv/bin/python -I bench/results/2026-11-29-zoom-passes/combine.py EP_ROOT EP_DIR HAGRID_DIR
EP_DIR and HAGRID_DIR each hold first/ and second/ from litert_masks.html (#…/first and #…/second) and first.json,
the first run's result, whose `boxes` names the zoomed images. EP is scored only on the zoomed images. For HaGRID
each rule's masks go to HAGRID_DIR/combined_<rule>/ for bench/finger_core.py --masks.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_zoom_background import box_mask

RULES = {
    "first": lambda a, b, ins: a >= 0.5,
    "max": lambda a, b, ins: (a >= 0.5) | (ins & (b >= 0.5)),
    "replace": lambda a, b, ins: np.where(ins, b >= 0.5, a >= 0.5),
    **{f"strict{t}": (lambda t: lambda a, b, ins: np.where(ins, (b >= 0.5) | (a >= t), a >= 0.5))(t)
       for t in (0.6, 0.7, 0.8, 0.9)},
}


def load(path, shape=None):
    im = Image.open(path).convert("L")
    if shape is not None:
        im = im.resize(shape[::-1], Image.BILINEAR)
    return np.asarray(im) / 255.0


def main():
    ep_root, ep, hagrid = map(Path, sys.argv[1:4])
    boxes = json.loads((ep / "first.json").read_text())["boxes"]
    acc = {r: np.zeros(5) for r in RULES}
    for i, box in sorted(boxes.items()):
        gt = np.array(Image.open(ep_root / "test" / f"{i}.png")) > 0
        ins = box_mask(box, gt.shape)
        a, b = load(ep / "first" / f"{i}.png", gt.shape), load(ep / "second" / f"{i}.png", gt.shape)
        for r, rule in RULES.items():
            z = rule(a, b, ins)
            acc[r] += [(z & ~gt).sum(), (~gt).sum(), (z & gt).sum(), gt.sum(), (z | gt).sum()]
    print(f"EP zoomed images {len(boxes)}")
    for r, (fp, bg, tp, gp, un) in acc.items():
        print(f"{r}\tbackground errors {fp / bg:.4%}\trecall {tp / gp:.4%}\tiou {tp / un:.5f}")

    boxes = json.loads((hagrid / "first.json").read_text())["boxes"]
    for r in RULES:
        (hagrid / f"combined_{r}").mkdir(exist_ok=True)
    files = sorted((hagrid / "first").glob("*.png"))
    for f in files:
        a, b = load(f), load(hagrid / "second" / f.name)
        ins = box_mask(boxes[f.stem], a.shape) if f.stem in boxes else np.zeros(a.shape, bool)
        for r, rule in RULES.items():
            Image.fromarray((rule(a, b, ins) * 255).astype(np.uint8)).save(hagrid / f"combined_{r}" / f.name)
    print(f"HaGRID masks {len(files)}, zoomed {len(boxes)}")


if __name__ == "__main__":
    main()
