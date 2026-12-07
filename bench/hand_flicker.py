"""Temporal flicker of the hand zoom (#156, #161) on the synthetic pan clips of bench/flicker.py (#180).

usage (from kirinuki/):
  .venv/bin/python bench/hand_flicker.py OUT.json [--list LIST] [--limit N] [--frames F] [--step PX] [--scale S]
      [--lags K[,K]] [--skip N] [--path pan|turn] [--video [--truth DIR]]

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
made. s3fm takes the boxes from the skin blobs of each frame, s3fmh only those that overlap a hand HandLandmarker finds in
the frame, and 6fm keeps the larger probability of the two passes inside the 6f boxes (#194). 6fc100 is 6fm without the
pieces under 100 px that only the one pass adds (bench/hand_keep.py, #198), and 6fh the same with hysteresis over the
clip (hand_keep.sticky, #200). Differences are paired against base over clips. --skip N scores only the pairs after
frame N, so a lagged configuration is not charged for its first frames without boxes, which the browser pays once per
session.
--video (#188) reads real clips instead: each line of LIST is a video (640x480, relative to LIST) and the 1-based frame
to start from, and FRAMES consecutive frames are read from a camera that does not move. --truth (#190) points at IPN
Hand's segment/ folder of hand masks: hand_recall is the share of the true hand that a configuration's mask covers, and
edge_recall the same over the band within EDGE pixels of the hand's outline, where thin fingers are; both average over
the scored frames that show at least MIN_HAND hand pixels, and a clip without such frames is left out of them.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cutout import to_640x480
from hand_keep import apply as keep_rule, sticky
from hand_zoom import KIRINUKI, hand_extents as hands, image, landmarker, near_hands, skin_boxes, square, vision, \
    BaseOptions, zoomed

W, H = 640, 480
EDGE, MIN_HAND = 3, 500
SCALE = 1.1


def configs(seg, detector, lags):
    def masks(rgb):
        return [m.numpy_view().squeeze().copy() for m in seg.segment(image(rgb)).confidence_masks]

    def person(rgb):
        return 1.0 - masks(rgb)[0]

    def base(rgb, first, i, st):
        return 1.0 - first[0]

    def every(n, lag=0, shift=False, keep=False):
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
            return zoomed(person, [square(lo, hi, 6, W, H, fit=True) for lo, hi in moved], rgb, 1.0 - first[0], keep)
        return run

    def s3fm(rgb, first, i, st):
        return zoomed(person, skin_boxes(first, 3, fit=True), rgb, 1.0 - first[0], keep=True)

    def s3fmh(rgb, first, i, st):
        boxes = near_hands(skin_boxes(first, 3, fit=True), hands(detector, rgb))
        return zoomed(person, boxes, rgb, 1.0 - first[0], keep=True)

    def kept(rule):
        six = every(1)

        def run(rgb, first, i, st):
            return keep_rule(rule, u8(1.0 - first[0]), u8(six(rgb, first, i, st))) / 255.0
        return run

    def hysteresis():
        six = every(1)

        def run(rgb, first, i, st):
            return sticky(u8(1.0 - first[0]), u8(six(rgb, first, i, st)), st) / 255.0
        return run

    runs = {"base": base, "6f": every(1), "6f_every3": every(3), "6fm": every(1, keep=True), "s3fm": s3fm,
            "s3fmh": s3fmh, "6fc100": kept("c100"), "6fh": hysteresis()}
    runs.update({f"6f_every3_lag{k}": every(3, k) for k in lags})
    runs.update({f"6f_every3_lag{k}_shift" if k else "6f_every3_shift": every(3, k, True) for k in [0, *lags]})
    return masks, runs


def u8(p):
    return np.round(np.clip(p, 0, 1) * 255).astype(np.uint8)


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


def truth(args, line):
    """IPN Hand's hand mask of each frame of a filmed clip, at the frame size."""
    stem = Path(line.rsplit(" ", 1)[0]).stem
    start = int(line.rsplit(" ", 1)[1])
    paths = [Path(args.truth) / stem / f"{stem}_{start + i:06d}.jpg" for i in range(args.frames)]
    return [cv2.resize(cv2.imread(str(q), cv2.IMREAD_GRAYSCALE), (W, H)) > 127 for q in paths]


def recall(ms, gts):
    """hand_recall and edge_recall over the frames with a visible hand, or {} when there is none."""
    kernel = np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8)
    hand, edge = [], []
    for m, g in zip(ms, gts):
        if g.sum() >= MIN_HAND:
            band = g & ~cv2.erode(g.astype(np.uint8), kernel).astype(bool)
            hand.append((m & g).sum() / g.sum())
            edge.append((m & band).sum() / band.sum())
    return {"hand_recall": float(np.mean(hand)), "edge_recall": float(np.mean(edge))} if hand else {}


def paired(rows, name, key):
    rows = [r for r in rows if key in r["base"]]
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
    ap.add_argument("--truth")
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
        gts = truth(args, line)[args.skip:] if args.truth else None
        for name, ms in out.items():
            f, x = pair_flicker(offsets, ms, args.skip)
            off = np.mean([(m ^ m6).sum() for m, m6 in zip(ms[args.skip:], out["6f"][args.skip:])])
            row[name] = {"flicker": f, "xor_px": x, "off_6f": float(off)}
            if gts:
                row[name].update(recall(ms[args.skip:], gts))
        rows.append(row)

    summary = {"clips": len(rows), "frames": args.frames, "step_px": args.step, "skip": args.skip}
    keys = [k for k in ("flicker", "xor_px", "off_6f", "hand_recall", "edge_recall") if any(k in r["base"] for r in rows)]
    if args.truth:
        summary["clips_with_hand"] = sum("hand_recall" in r["base"] for r in rows)
    for name in runs:
        summary[name] = {k: float(np.mean([r[name][k] for r in rows if k in r[name]])) for k in keys}
        if name != "base":
            for k in (k for k in keys if k != "off_6f"):
                m, se, worse, better = paired(rows, name, k)
                summary[name][f"{k}_minus_base"] = {"mean": m, "se": se, "worse_clips": worse, "better_clips": better}
    Path(args.out).write_text(json.dumps({"args": vars(args), "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
