"""Score person segmenters on IPN Hand's hand masks: people and rooms that no kirinuki model was trained on (#217).

usage: .venv/bin/python bench/eval_ipn_hand.py IPN_DIR OUT_JSON [--per-video N] [--models a,b,...]
IPN_DIR holds videos/<stem>.avi and segment/<stem>/<stem>_<frame:06d>.jpg (IPN Hand's hand masks, 320x240, frame
numbers from 1). Videos whose frame count differs from their mask count are skipped: in those the masks drift tens of
frames away from the video (15 of the 200), so a mask lands on the wrong frame. From each remaining video with masks it takes N frames evenly spaced over the masked frames and keeps those with
at least MIN_HAND hand pixels. Each model's confidence is resized to the mask size and cut at 0.5.
Per frame:
  hand_recall   share of true hand pixels the model calls person
  edge_recall   the same share inside the outer EDGE px of the hand, where fingers thin out
  person_area   share of the frame the model calls person. IPN Hand has no person mask, so this is only a guard:
                recall bought by spilling onto the background shows up as a larger area
A frame is "near" when the hand covers at least NEAR of the frame. Per video the frame values are averaged, in all
frames and in near frames. The printed table gives each model's mean over videos, and for every model after the first
the paired difference from the first with its standard error over videos and the count of videos where it is higher
and lower. Everything is written to OUT_JSON. Frames and masks stay local: CC BY 4.0 does not license likenesses.
"""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from eval_person_iou import MODELS, segmenter

EDGE, MIN_HAND, NEAR = 3, 500, 0.04
METRICS = ["hand_recall", "edge_recall", "person_area"]
DEFAULT_MODELS = "selfie_segmenter,selfie_multiclass_256x256,sg_ft_e8_cos1e3_hard_e8z_s0,sg_gs_s0,sg_gs_s1,sg_gs_s2"
STUDENT = MODELS["selfie_segmenter"]


def frames(ipn, per_video, skipped):
    """(video stem, frame number, rgb, hand mask) for the sampled frames of every aligned video with masks."""
    for mask_dir in sorted((ipn / "segment").iterdir()):
        numbers = sorted(int(q.stem.rsplit("_", 1)[1]) for q in mask_dir.glob("*.jpg"))
        cap = cv2.VideoCapture(str(ipn / "videos" / f"{mask_dir.name}.avi"))
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(numbers):
            skipped.append(mask_dir.name)
            cap.release()
            continue
        for n in [numbers[i] for i in np.linspace(0, len(numbers) - 1, per_video).round().astype(int)]:
            gt = cv2.imread(str(mask_dir / f"{mask_dir.name}_{n:06d}.jpg"), cv2.IMREAD_GRAYSCALE) > 127
            if gt.sum() < MIN_HAND:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, n - 1)
            ok, bgr = cap.read()
            assert ok, f"cannot read frame {n} of {mask_dir.name}"
            yield mask_dir.name, n, np.ascontiguousarray(bgr[:, :, ::-1]), gt
        cap.release()


def frame_stats(pred, gt):
    edge = gt & ~cv2.erode(gt.astype(np.uint8), np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8)).astype(bool)
    return {"hand_recall": (pred & gt).sum() / gt.sum(), "edge_recall": (pred & edge).sum() / edge.sum(),
            "person_area": pred.mean()}


def paired(per_video, base, name, subset, key):
    pairs = [(v[name][subset][key], v[base][subset][key]) for v in per_video.values() if v[base][subset]]
    d = np.array([a - b for a, b in pairs])
    return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "higher": int((d > 0).sum()), "lower": int((d < 0).sum()), "videos": len(d)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ipn", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-video", type=int, default=20)
    p.add_argument("--models", default=DEFAULT_MODELS)
    args = p.parse_args()
    names = args.models.split(",")
    segs = {name: segmenter(name) for name in names}
    rows, skipped = [], []
    for video, n, rgb, gt in frames(args.ipn, args.per_video, skipped):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        row = {"video": video, "frame": n, "hand_share": float(gt.mean())}
        for name in names:
            conf = np.squeeze(MODELS.get(name, STUDENT)([m.numpy_view() for m in segs[name].segment(image).confidence_masks]))
            pred = cv2.resize(conf.astype(np.float32), gt.shape[::-1], interpolation=cv2.INTER_LINEAR) >= 0.5
            row[name] = {k: float(v) for k, v in frame_stats(pred, gt).items()}
        rows.append(row)
    per_video = {}
    for video in sorted({r["video"] for r in rows}):
        mine = [r for r in rows if r["video"] == video]
        per_video[video] = {name: {
            subset: {k: float(np.mean([r[name][k] for r in sel])) for k in METRICS} if sel else {}
            for subset, sel in (("all", mine), ("near", [r for r in mine if r["hand_share"] >= NEAR]))
        } for name in names}
    summary = {}
    for subset in ("all", "near"):
        for name in names:
            vals = [v[name][subset] for v in per_video.values() if v[name][subset]]
            summary.setdefault(subset, {})[name] = {
                "videos": len(vals), "frames": sum(1 for r in rows if subset == "all" or r["hand_share"] >= NEAR),
                **{k: float(np.mean([x[k] for x in vals])) for k in METRICS},
                **({f"diff_{k}": paired(per_video, names[0], name, subset, k) for k in METRICS} if name != names[0] else {}),
            }
    args.out.write_text(json.dumps({"skipped": skipped, "summary": summary, "per_video": per_video, "frames": rows}, indent=1))
    print(f"skipped {len(skipped)} videos whose frame count differs from their mask count")
    print("| subset | model | videos | frames | " + " | ".join(METRICS) + " | " +
          " | ".join(f"diff {k} vs {names[0]}" for k in METRICS) + " |")
    print("| --- " * (4 + 2 * len(METRICS)) + "|")
    for subset, models in summary.items():
        for name, m in models.items():
            diffs = [m.get(f"diff_{k}") for k in METRICS]
            cells = ["-" if d is None else f"{d['mean']:+.4f} ± {d['se']:.4f} ({d['higher']}↑ {d['lower']}↓)" for d in diffs]
            print(f"| {subset} | {name} | {m['videos']} | {m['frames']} | " +
                  " | ".join(f"{m[k]:.4f}" for k in METRICS) + " | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
