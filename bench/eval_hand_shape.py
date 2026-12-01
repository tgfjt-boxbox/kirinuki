"""Hand shape: how closely each mask follows the hand outline inside Open Images hand boxes.

usage: PYTHONPATH=bench .venv/bin/python bench/eval_hand_shape.py OUT_JSON NAME=MASK_DIR...
Ground truth is the union of Open Images person masks (bench/openimages_hand_index.py), boxes with
MIN_COVERAGE <= coverage < MAX_COVERAGE. Above MAX_COVERAGE the hand lies in front of the body, the box
is almost all person, and the outline is not measured. Masks are DIR/<ImageID>.png as
bench/browser/litert_masks.html writes them (person probability, 8-bit), resized bilinearly to the image.

Per box, inside the box padded by PAD on each side:
  iou         IoU at 0.5
  boundary_f  boundary F-score, tolerance BOUNDARY_TOLERANCE of the padded box diagonal
  soft_error  mean |probability - ground truth|; a blurred or fattened outline raises it even when the
              0.5 contour is in place
The first NAME is the reference; every other NAME gets the mean paired difference and its SE clustered by image.
"""
import csv
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from compare import clustered_paired_se
from eval_person_iou import boundary_f

ROOT = Path("data/openimages")
MIN_COVERAGE, MAX_COVERAGE = 0.3, 0.9
PAD = 0.15
BOUNDARY_TOLERANCE = 0.025
METRICS = ("iou", "boundary_f", "soft_error")


def boxes():
    out = defaultdict(list)
    for r in csv.DictReader(open(ROOT / "hand_eval_index_test.csv")):
        if MIN_COVERAGE <= float(r["coverage"]) < MAX_COVERAGE:
            out[r["ImageID"]].append((tuple(float(r[k]) for k in ("XMin", "XMax", "YMin", "YMax")), r["PersonMasks"].split(";")))
    return out


def gt_union(paths, size, zips):
    union = np.zeros(size[::-1], bool)
    for p in paths:
        z = zips.setdefault(p[0], zipfile.ZipFile(ROOT / "test-masks" / f"test-masks-{p[0]}.zip"))
        union |= np.array(Image.open(io.BytesIO(z.read(p))).convert("L").resize(size, Image.NEAREST)) > 0
    return union


def padded(box, w, h):
    x0, x1, y0, y1 = box
    px, py = PAD * (x1 - x0), PAD * (y1 - y0)
    return (slice(max(0, round((y0 - py) * h)), min(h, round((y1 + py) * h))),
            slice(max(0, round((x0 - px) * w)), min(w, round((x1 + px) * w))))


def scores(prob, gt):
    pred = prob >= 0.5
    union = (pred | gt).sum()
    iou = float((pred & gt).sum() / union) if union else 1.0
    return {"iou": iou, "boundary_f": boundary_f(pred, gt, BOUNDARY_TOLERANCE), "soft_error": float(np.abs(prob - gt).mean())}


def main():
    out_path = Path(sys.argv[1])
    models = dict(a.split("=", 1) for a in sys.argv[2:])
    zips = {}
    keys, rows, skipped = [], defaultdict(list), defaultdict(int)
    for image_id, items in sorted(boxes().items()):
        paths = {n: Path(d) / f"{image_id}.png" for n, d in models.items()}
        missing = [n for n, p in paths.items() if not p.exists()]
        if missing:
            for n in missing:
                skipped[n] += 1
            continue
        with Image.open(ROOT / "test-images" / f"{image_id}.jpg") as im:
            size = im.size
        probs = {n: np.asarray(Image.open(p).convert("L").resize(size, Image.BILINEAR), np.float32) / 255 for n, p in paths.items()}
        for k, (box, masks) in enumerate(items):
            sl = padded(box, *size)
            gt = gt_union(masks, size, zips)[sl]
            if gt.size == 0:
                continue
            keys.append((image_id, k))
            for n in models:
                rows[n].append(scores(probs[n][sl], gt))
    if skipped:
        raise SystemExit(f"images without a mask: {dict(skipped)}")
    ref = next(iter(models))
    summary = {"boxes": len(keys), "images": len({k[0] for k in keys}), "coverage": [MIN_COVERAGE, MAX_COVERAGE],
               "pad": PAD, "boundary_tolerance": BOUNDARY_TOLERANCE, "reference": ref, "models": {}}
    for n in models:
        entry = {}
        for m in METRICS:
            v = np.array([r[m] for r in rows[n]])
            entry[m] = round(float(v.mean()), 4)
            if n != ref:
                d = v - np.array([r[m] for r in rows[ref]])
                entry[f"{m}_diff"] = round(float(d.mean()), 4)
                entry[f"{m}_diff_se"] = round(float(clustered_paired_se(keys, d)), 4)
        summary["models"][n] = entry
    out_path.write_text(json.dumps({"summary": summary, "per_box": [
        {"image": k[0], "box": k[1], **{n: rows[n][i] for n in models}} for i, k in enumerate(keys)]}))
    print(f"{summary['boxes']} boxes, {summary['images']} images, reference {ref}")
    print("| model | " + " | ".join(METRICS) + " |")
    print("| --- |" + " --- |" * len(METRICS))
    for n, e in summary["models"].items():
        cells = [f"{e[m]:.4f}" + (f" ({e[m + '_diff']:+.4f} ± {e[m + '_diff_se']:.4f})" if n != ref else "") for m in METRICS]
        print(f"| {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
