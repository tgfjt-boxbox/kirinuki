"""Hand shape against the hand outlines a person picked (#112, #120).

usage: PYTHONPATH=bench .venv/bin/python bench/eval_hand_gt.py GT_DIR OUT_JSON NAME=MASK_DIR...
GT_DIR is the output of `bench/hand_gt_candidates.py finalize`. MASK_DIR holds <image stem>.png person
probabilities (8-bit, any size, resized bilinearly to the 640x480 frame as bench/finger_core.py reads them), as
bench/browser/litert_masks.html writes them; `{list}` in MASK_DIR becomes each mask's list (peace_300, palm_300).

The ground truth takes the crop border as background, so a body behind the hand is black there. Only the region
near the hand is scored: the landmark hull dilated as in hand_gt_candidates.hand_hull. Inside it:
  iou         IoU at 0.5
  boundary_f  boundary F-score of the boundary pixels inside the region, tolerance BOUNDARY_TOLERANCE of the crop
              diagonal
  soft_error  mean |probability - ground truth|
The first NAME is the reference; every other NAME gets the mean paired difference and its SE over masks, overall
and per list.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from compare import clustered_paired_se
from cutout import SIZE
from eval_person_iou import boundary, dilate
from hand_gt_candidates import hand_hull

BOUNDARY_TOLERANCE = 0.025
METRICS = ("iou", "boundary_f", "soft_error")


def region_boundary_f(pred, gt, region):
    r = max(1, round(BOUNDARY_TOLERANCE * np.hypot(*gt.shape)))
    bp, bg = boundary(pred) & region, boundary(gt) & region
    if not bp.any() or not bg.any():
        return float(bp.any() == bg.any())
    precision = (bp & dilate(bg, r)).sum() / bp.sum()
    recall = (bg & dilate(bp, r)).sum() / bg.sum()
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def scores(prob, gt, region):
    pred = prob >= 0.5
    p, g = pred[region], gt[region]
    union = (p | g).sum()
    return {"iou": float((p & g).sum() / union) if union else 1.0,
            "boundary_f": region_boundary_f(pred, gt, region),
            "soft_error": float(np.abs(prob[region] - g).mean())}


def summarize(keys, rows, names, ref):
    out = {}
    for n in names:
        entry = {}
        for m in METRICS:
            v = np.array([r[m] for r in rows[n]])
            entry[m] = round(float(v.mean()), 4)
            if n != ref:
                d = v - np.array([r[m] for r in rows[ref]])
                entry[f"{m}_diff"] = round(float(d.mean()), 4)
                entry[f"{m}_diff_se"] = round(float(clustered_paired_se(keys, d)), 4)
        out[n] = entry
    return out


def table(title, summary, ref):
    print(f"\n{title}\n| model | " + " | ".join(METRICS) + " |\n| --- |" + " --- |" * len(METRICS))
    for n, e in summary.items():
        cells = [f"{e[m]:.4f}" + (f" ({e[m + '_diff']:+.4f} ± {e[m + '_diff_se']:.4f})" if n != ref else "") for m in METRICS]
        print(f"| {n} | " + " | ".join(cells) + " |")


def main():
    gt_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    pairs = [a.split("=", 1) for a in sys.argv[3:]]
    models = dict(pairs)
    if len(models) != len(pairs):
        raise SystemExit("each NAME must appear once")
    names, ref = list(models), next(iter(models))
    entries = json.loads((gt_dir / "index.json").read_text())["masks"]
    if not entries:
        raise SystemExit(f"{gt_dir / 'index.json'} lists no masks")
    keys, lists, rows, missing = [], [], {n: [] for n in names}, []
    for e in entries:
        stem = Path(e["image"]).stem
        paths = {n: Path(d.replace("{list}", e["list"])) / f"{stem}.png" for n, d in models.items()}
        missing += [str(p) for p in paths.values() if not p.exists()]
        if missing:
            continue
        x0, y0, x1, y1 = e["box"]
        landmarks = np.array(e["landmarks"])
        gt = np.array(Image.open(gt_dir / f"{e['id']}.png")) > 0
        region = hand_hull(landmarks, e["box"], float(np.linalg.norm(landmarks[0] - landmarks[9])))
        keys.append((e["id"],))
        lists.append(e["list"])
        for n, p in paths.items():
            prob = np.asarray(Image.open(p).convert("L").resize(SIZE, Image.BILINEAR), np.float32) / 255
            rows[n].append(scores(prob[y0:y1, x0:x1], gt, region))
    if missing:
        raise SystemExit(f"{len(missing)} model masks missing, first {missing[:3]}")
    result = {"masks": len(keys), "reference": ref, "boundary_tolerance": BOUNDARY_TOLERANCE,
              "models": summarize(keys, rows, names, ref), "per_list": {}}
    table(f"all: {len(keys)} masks, reference {ref}", result["models"], ref)
    for name in sorted(set(lists)):
        idx = [i for i, x in enumerate(lists) if x == name]
        sub = {n: [rows[n][i] for i in idx] for n in names}
        per = summarize([keys[i] for i in idx], sub, names, ref)
        result["per_list"][name] = {"masks": len(idx), "models": per}
        table(f"{name}: {len(idx)} masks", per, ref)
    out_path.write_text(json.dumps({"summary": result, "per_mask": [
        {"id": k[0], "list": lists[i], **{n: rows[n][i] for n in names}} for i, k in enumerate(keys)]}))


if __name__ == "__main__":
    main()
