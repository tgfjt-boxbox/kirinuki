"""Temporal flicker of the hand zoom (#156, #161) on the synthetic pan clips of bench/flicker.py (#180).

usage (from kirinuki/):
  .venv/bin/python bench/hand_flicker.py OUT.json [--list LIST] [--limit N] [--frames F] [--step PX] [--scale S]
      [--lags K[,K]] [--skip N] [--path pan|turn] [--video]

Each clip pans a 640x480 window over a HaGRID still upscaled by SCALE, STEP pixels per frame on both axes, as
flicker.py does. Consecutive masks (person probability >= 0.5) are compared on their overlap in source coordinates.
flicker = |A xor B| / |A or B|, xor_px = |A xor B| in pixels, so a change at the hand is not diluted by the body.
off_6f = |M xor M_6f| in pixels between a configuration's mask and the 6f mask of the same frame, over the scored
frames: flicker does not see a held box that has lost the hand, off_6f does. --path turn pans out for the first half of
the clip and back for the second, so a box predicted from the motion overshoots at the turn.
Configurations: base is the one pass; 6f runs HandLandmarker on every frame; 6f_every3 runs it on every third frame and
holds those boxes in frame coordinates in between, as gpuHandZoomSegmenter's detectEvery = 3 does in the browser;
6f_every3_lagK models the browser's worker path (#171, #182): a request goes out on every third frame that has no
request in flight, and its boxes replace the held ones K frames later. A _shift suffix (#186) moves each held hand by
the velocity between it and the nearest hand of the detection before, out to the current frame, before the box is
made. s3fm takes the boxes from the skin blobs of each frame. Differences are paired against base over clips. --skip N
scores only the pairs after frame N, so a lagged configuration is not charged for its first frames without boxes,
which the browser pays once per session.
--video (#188) reads real clips instead: each line of LIST is a video (640x480, relative to LIST) and the 1-based frame
to start from, and FRAMES consecutive frames are read from a camera that does not move.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cutout import to_640x480
from hand_zoom import KIRINUKI, image, landmarker, skin_boxes, square, vision, BaseOptions, zoomed

W, H = 640, 480
SCALE = 1.1


def configs(seg, detector, lags):
    def masks(rgb):
        return [m.numpy_view().squeeze().copy() for m in seg.segment(image(rgb)).confidence_masks]

    def person(rgb):
        return 1.0 - masks(rgb)[0]

    def base(rgb, first, i, st):
        return 1.0 - first[0]

    def every(n, lag=0, shift=False):
        def run(rgb, first, i, st):
            if "due" not in st:
                if st["idle"] % n == 0:
                    st["pending"], st["due"] = (i, hands(detector, rgb)), i + lag
                st["idle"] += 1
            if st.get("due", i + 1) <= i:
                st["prev"], st["held"] = st.get("held"), st.pop("pending")
                del st["due"]
            held = st.get("held", (i, []))
            moved = predicted(st.get("prev"), held, i) if shift else held[1]
            return zoomed(person, [square(lo, hi, 6, W, H, fit=True) for lo, hi in moved], rgb, 1.0 - first[0])
        return run

    def s3fm(rgb, first, i, st):
        return zoomed(person, skin_boxes(first, 3, fit=True), rgb, 1.0 - first[0], keep=True)

    runs = {"base": base, "6f": every(1), "6f_every3": every(3), "s3fm": s3fm}
    runs.update({f"6f_every3_lag{k}": every(3, k) for k in lags})
    runs.update({f"6f_every3_lag{k}_shift" if k else "6f_every3_shift": every(3, k, True) for k in [0, *lags]})
    return masks, runs


def hands(detector, rgb):
    """The landmark extents (lo, hi) of each detected hand, from which hand_zoom.square makes the box."""
    h, w, _ = rgb.shape
    lms = [np.array([(q.x * w, q.y * h) for q in hand]) for hand in detector.detect(image(rgb)).hand_landmarks]
    return [(lm.min(0), lm.max(0)) for lm in lms]


def predicted(prev, held, i):
    """Moves each held hand by the velocity of its nearest hand in the detection before, out to frame i."""
    t1, now = held
    if not prev or not prev[1]:
        return now
    t0, before = prev
    out = []
    for lo, hi in now:
        c = (lo + hi) / 2
        c0 = min(((a + b) / 2 for a, b in before), key=lambda q: np.hypot(*(q - c)))
        d = (c - c0) * (i - t1) / (t1 - t0)
        out.append((lo + d, hi + d))
    return out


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


def panned(args):
    """(name, frames, offsets) of each synthetic clip: a window panned over an upscaled still."""
    ticks = [min(i, args.frames - 1 - i) if args.path == "turn" else i for i in range(args.frames)]
    offsets = [(t * args.step, t * args.step) for t in ticks]
    for line in Path(args.list).read_text().split()[:args.limit]:
        base = to_640x480(Image.open(Path(args.list).parent / line).convert("RGB"))
        src = np.array(base.resize((round(W * args.scale), round(H * args.scale)), Image.BILINEAR))
        assert max(ticks) * args.step + H <= src.shape[0], "pan leaves the source"
        yield line, [np.ascontiguousarray(src[oy:oy + H, ox:ox + W]) for ox, oy in offsets], offsets


def filmed(args):
    """(name, frames, offsets) of each real clip: FRAMES consecutive frames of a video from a still camera."""
    for line in Path(args.list).read_text().splitlines()[:args.limit]:
        video, start = line.rsplit(" ", 1)
        cap = cv2.VideoCapture(str(Path(args.list).parent / video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start) - 1)
        frames = [cap.read()[1] for _ in range(args.frames)]
        cap.release()
        assert all(f is not None and f.shape == (H, W, 3) for f in frames), f"cannot read {line}"
        yield line, [np.ascontiguousarray(f[:, :, ::-1]) for f in frames], [(0, 0)] * args.frames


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
    ap.add_argument("--path", choices=("pan", "turn"), default="pan")
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()

    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(KIRINUKI / "models" / "selfie_multiclass_256x256.tflite")),
        output_confidence_masks=True))
    masks, runs = configs(seg, landmarker(), [int(k) for k in args.lags.split(",") if k])
    rows = []
    for line, frames, offsets in (filmed if args.video else panned)(args):
        out = {name: [] for name in runs}
        state = {name: {"idle": 0} for name in runs}
        for i, rgb in enumerate(frames):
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
