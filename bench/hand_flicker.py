"""Temporal flicker of the hand zoom (#156, #161) on the synthetic pan clips of bench/flicker.py (#180).

usage (from kirinuki/):
  .venv/bin/python bench/hand_flicker.py OUT.json [--list LIST] [--limit N] [--frames F] [--step PX] [--scale S]
      [--lags K[,K]] [--skip N]

Each clip pans a 640x480 window over a HaGRID still upscaled by SCALE, STEP pixels per frame on both axes, as
flicker.py does. Consecutive masks (person probability >= 0.5) are compared on their overlap in source coordinates.
flicker = |A xor B| / |A or B|, xor_px = |A xor B| in pixels, so a change at the hand is not diluted by the body.
off_6f = |M xor M_6f| in pixels between a configuration's mask and the 6f mask of the same frame, over the scored
frames: flicker does not see a held box that has lost the hand, off_6f does.
Configurations: base is the one pass; 6f runs HandLandmarker on every frame; 6f_every3 runs it on every third frame and
holds those boxes in frame coordinates in between, as gpuHandZoomSegmenter's detectEvery = 3 does in the browser;
6f_every3_lagK models the browser's worker path (#171, #182): a request goes out on every third frame that has no
request in flight, and its boxes replace the held ones K frames later. s3fm takes the boxes from the skin blobs of each
frame. Differences are paired against base over clips. --skip N scores only the pairs after frame N, so a lagged
configuration is not charged for its first frames without boxes, which the browser pays once per session.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cutout import to_640x480
from hand_zoom import KIRINUKI, hand_boxes, image, landmarker, skin_boxes, vision, BaseOptions, zoomed

W, H = 640, 480
SCALE = 1.1


def configs(seg, detector, lags):
    def masks(rgb):
        return [m.numpy_view().squeeze().copy() for m in seg.segment(image(rgb)).confidence_masks]

    def person(rgb):
        return 1.0 - masks(rgb)[0]

    def base(rgb, first, i, st):
        return 1.0 - first[0]

    def every(n, lag=0):
        def run(rgb, first, i, st):
            if "due" not in st:
                if st["idle"] % n == 0:
                    st["pending"], st["due"] = list(hand_boxes(detector, rgb, 6, fit=True)), i + lag
                st["idle"] += 1
            if st.get("due", i + 1) <= i:
                st["boxes"] = st.pop("pending")
                del st["due"]
            return zoomed(person, st["boxes"], rgb, 1.0 - first[0])
        return run

    def s3fm(rgb, first, i, st):
        return zoomed(person, skin_boxes(first, 3, fit=True), rgb, 1.0 - first[0], keep=True)

    runs = {"base": base, "6f": every(1), "6f_every3": every(3), "s3fm": s3fm}
    runs.update({f"6f_every3_lag{k}": every(3, k) for k in lags})
    return masks, runs


def pair_flicker(offsets, masks, skip=0):
    flicker, xor_px = [], []
    for (ax, ay), (bx, by), a, b in list(zip(offsets, offsets[1:], masks, masks[1:]))[skip:]:
        dx, dy = bx - ax, by - ay
        a = a[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)]
        b = b[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
        x, u = int((a ^ b).sum()), int((a | b).sum())
        flicker.append(x / u if u else 0.0)
        xor_px.append(x)
    return float(np.mean(flicker)), float(np.mean(xor_px))


def paired(rows, name, key):
    d = np.array([r[name][key] - r["base"][key] for r in rows])
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), int((d > 0).sum()), int((d < 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--list", default="data/hagrid_v1/peace_300.txt")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--scale", type=float, default=SCALE)
    ap.add_argument("--lags", default="")
    ap.add_argument("--skip", type=int, default=0)
    args = ap.parse_args()

    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(KIRINUKI / "models" / "selfie_multiclass_256x256.tflite")),
        output_confidence_masks=True))
    masks, runs = configs(seg, landmarker(), [int(k) for k in args.lags.split(",") if k])
    offsets = [(i * args.step, i * args.step) for i in range(args.frames)]
    rows = []
    for line in Path(args.list).read_text().split()[:args.limit]:
        base = to_640x480(Image.open(Path(args.list).parent / line).convert("RGB"))
        src = np.array(base.resize((round(W * args.scale), round(H * args.scale)), Image.BILINEAR))
        assert (args.frames - 1) * args.step + H <= src.shape[0], "pan leaves the source"
        out = {name: [] for name in runs}
        state = {name: {"idle": 0, "boxes": []} for name in runs}
        for i, (ox, oy) in enumerate(offsets):
            rgb = np.ascontiguousarray(src[oy:oy + H, ox:ox + W])
            first = masks(rgb)
            for name, run in runs.items():
                out[name].append(run(rgb, first, i, state[name]) >= 0.5)
        row = {"image": line}
        for name, ms in out.items():
            f, x = pair_flicker(offsets, ms, args.skip)
            off = np.mean([(m ^ m6).sum() for m, m6 in zip(ms[args.skip:], out["6f"][args.skip:])])
            row[name] = {"flicker": f, "xor_px": x, "off_6f": float(off)}
        rows.append(row)

    summary = {"clips": len(rows), "frames": args.frames, "step_px": args.step, "skip": args.skip}
    for name in runs:
        summary[name] = {k: float(np.mean([r[name][k] for r in rows])) for k in ("flicker", "xor_px", "off_6f")}
        if name != "base":
            for k in ("flicker", "xor_px"):
                m, se, worse, better = paired(rows, name, k)
                summary[name][f"{k}_minus_base"] = {"mean": m, "se": se, "worse_clips": worse, "better_clips": better}
    Path(args.out).write_text(json.dumps({"args": vars(args), "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
