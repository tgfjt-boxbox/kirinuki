"""Moving-camera sequences with ground truth, made from EasyPortrait test photos of many people (#304).

The video weights (`--prev-mask` runs, npm `video: true`) read their own previous output. Real video with ground truth
exists only of the one person in data/gt1080 and gs6, so this tool moves a 4:3 window over a still photo to make a
640x480 sequence whose ground truth is the photo's person mask cut the same way.

usage (from kirinuki/):
  .venv/bin/python -I bench/ep_sequence.py make OUT [--n 50] [--frames 24] [--seed 0]
  .venv/bin/python -I bench/ep_sequence.py run RUN_DIR OUT MASK_DIR [--single]
  .venv/bin/python -I bench/ep_sequence.py score OUT NAME=MASK_DIR...

make writes OUT/frames/<seq>_<t>.jpg, OUT/gt/<seq>_<t>.png (person = 255) and OUT/seq.txt (ids in order), for three
kinds of sequence, --n each, from data/easyportrait (ids_all.txt):
  slow  the window pans and zooms gently (peak motion about 1% of the photo width per frame)
  fast  the same, about 5% per frame
  cut   slow motion on one person, then at frame --frames/2 a different person's photo (a hard scene change)
run feeds the frames of each sequence in order to a train/run.py student, squashed 640x480 -> its input size, and gives a
--prev-mask student its own previous probability (empty on a sequence's first frame) unless --single. It writes
<id>.png (8-bit, input size), like the browser path's masks. Runs on the CPU.
score prints, per kind, the mean person IoU at 640x480 (both cut at 0.5), the share of frames under 0.95 (the north-star
yardstick of state/kirinuki.md) and, for cut, the mean over the 4 frames after the change.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

KIRINUKI = Path(__file__).resolve().parents[1]
EP = KIRINUKI / "data/easyportrait"
KINDS = {"slow": (0.04, 48), "fast": (0.10, 12)}
AFTER_CUT = 4


def window(photo_size, person, scale, dx, dy):
    """The 4:3 crop box (x0, y0, x1, y1) for a photo of photo_size whose person mask rows start at person[0] and end at
    person[1]: `scale` of the photo width, centred on the photo's middle column and the upper part of the person, moved
    by (dx, dy) photo widths, and kept inside the photo."""
    w_img, h_img = photo_size
    w = min(w_img * scale, h_img * 4 / 3)
    h = w * 3 / 4
    cx = w_img / 2 + dx * w_img
    cy = person[0] + 0.55 * h + dy * w_img
    cx = min(max(cx, w / 2), w_img - w / 2)
    cy = min(max(cy, h / 2), h_img - h / 2)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def path(rng, frames, amp, period):
    """Smooth per-frame (scale, dx, dy): sines of the given amplitude and period (frames) with random phases."""
    ph = rng.uniform(0, 2 * math.pi, 3)
    s0 = rng.uniform(0.8, 0.95)
    return [(s0 * (1 + 0.5 * amp * math.sin(2 * math.pi * t / period + ph[0])),
             amp * math.sin(2 * math.pi * t / period + ph[1]),
             0.5 * amp * math.sin(2 * math.pi * t / period + ph[2])) for t in range(frames)]


def make(a):
    ids = EP.joinpath("ids_all.txt").read_text().split()
    rng = np.random.default_rng(a.seed)
    pick = list(rng.choice(ids, size=6 * a.n, replace=False))
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    (a.out / "gt").mkdir(exist_ok=True)
    order, meta = [], []

    def load(i):
        img = Image.open(EP / "images" / f"{i}.jpg").convert("RGB")
        gt = Image.fromarray(((np.asarray(Image.open(EP / "test" / f"{i}.png")) > 0) * 255).astype(np.uint8))
        rows = np.flatnonzero((np.asarray(gt) > 0).any(1))
        return img, gt, (rows[0], rows[-1]) if len(rows) else (0, img.size[1])

    for kind in ("slow", "fast", "cut"):
        for k in range(a.n):
            first, second = pick.pop(), pick.pop()
            amp, period = KINDS["fast" if kind == "fast" else "slow"]
            moves = path(rng, a.frames, amp, period)
            name = f"{kind}{k:03d}"
            photos = {i: load(i) for i in {first, second}}
            for t, (scale, dx, dy) in enumerate(moves):
                img, gt, person = photos[second if kind == "cut" and t >= a.frames // 2 else first]
                box = window(img.size, person, scale, dx, dy)
                fid = f"{name}_{t:05d}"
                img.resize((640, 480), Image.BILINEAR, box=box).save(a.out / "frames" / f"{fid}.jpg", quality=92)
                Image.fromarray((np.asarray(gt.resize((640, 480), Image.BILINEAR, box=box)) >= 128).astype(np.uint8) * 255).save(
                    a.out / "gt" / f"{fid}.png")
                order.append(fid)
            meta.append({"seq": name, "kind": kind, "photos": [first, second] if kind == "cut" else [first]})
    (a.out / "seq.txt").write_text("\n".join(order) + "\n")
    (a.out / "meta.json").write_text(json.dumps({"seed": a.seed, "frames": a.frames, "sequences": meta}, indent=1))
    print(f"wrote {len(order)} frames, {len(meta)} sequences to {a.out}")


def run(a):
    sys.path.insert(0, str(KIRINUKI / "train"))
    from run import build
    args = json.loads((a.run_dir / "history.json").read_text())["args"]
    model = build(args)
    model.load_state_dict(torch.load(a.run_dir / "student.pt", map_location="cpu"))
    model.eval()
    size, recurrent = args["size"], args.get("prev_mask") and not a.single
    a.masks.mkdir(parents=True, exist_ok=True)
    prev, seq = None, None
    for fid in (a.out / "seq.txt").read_text().split():
        if fid.rsplit("_", 1)[0] != seq:
            prev, seq = None, fid.rsplit("_", 1)[0]
        img = Image.open(a.out / "frames" / f"{fid}.jpg").convert("RGB").resize((size, size), Image.BILINEAR)
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].float() / 127.5 - 1
        if recurrent:
            x = torch.cat([x, torch.zeros_like(x[:, :1]) if prev is None else prev], 1)
        with torch.no_grad():
            prev = torch.sigmoid(model(x))
        Image.fromarray(np.round(prev[0, 0].numpy() * 255).astype(np.uint8)).save(a.masks / f"{fid}.png")


def score(a):
    order = (a.out / "seq.txt").read_text().split()
    half = json.loads((a.out / "meta.json").read_text())["frames"] // 2
    iou = lambda m, g: (m & g).sum() / max((m | g).sum(), 1)
    kind = lambda fid: fid.split("_")[0].rstrip("0123456789")
    step = lambda fid: int(fid.rsplit("_", 1)[1])
    gt = {fid: np.asarray(Image.open(a.out / "gt" / f"{fid}.png")) >= 128 for fid in order}
    motion = {fid: 1 - iou(gt[fid], gt[prev]) for prev, fid in zip(order, order[1:])
              if prev.rsplit("_", 1)[0] == fid.rsplit("_", 1)[0] and not (kind(fid) == "cut" and step(fid) == half)}
    scores = {}
    for arg in a.models:
        name, d = arg.split("=", 1)
        scores[name] = {fid: iou(np.asarray(Image.open(Path(d) / f"{fid}.png").convert("L").resize((640, 480), Image.BILINEAR)) >= 128, gt[fid])
                        for fid in order}
    print(f"| model | kind | frames | IoU | < 0.95 | the {AFTER_CUT} frames after the cut |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, s in scores.items():
        for k in ("slow", "fast", "cut"):
            v = np.array([x for fid, x in s.items() if kind(fid) == k])
            after = np.mean([x for fid, x in s.items() if kind(fid) == "cut" and half <= step(fid) < half + AFTER_CUT])
            print(f"| {name} | {k} | {len(v)} | {v.mean():.4f} | {np.mean(v < 0.95):.3f} | {f'{after:.4f}' if k == 'cut' else '-'} |")
    bins = [0, 0.01, 0.02, 0.04, 0.08, 1]
    rng = list(zip(bins, bins[1:]))
    print(f"\nIoU by motion, 1 - IoU of the ground truth with the previous frame's (cuts and first frames left out)\n")
    print("| model | " + " | ".join(f"{lo}-{hi} ({sum(lo <= v < hi for v in motion.values())})" for lo, hi in rng) + " |")
    print("| --- " * (len(rng) + 1) + "|")
    for name, s in scores.items():
        print(f"| {name} | " + " | ".join(f"{np.mean([s[f] for f, v in motion.items() if lo <= v < hi]):.4f}" for lo, hi in rng) + " |")
    print(f"\nIoU on each frame after the cut (frame {half} is the new person's first)\n")
    print("| model | " + " | ".join(str(t) for t in range(half, 2 * half)) + " |")
    print("| --- " * (half + 1) + "|")
    for name, s in scores.items():
        print(f"| {name} | " + " | ".join(f"{np.mean([x for f, x in s.items() if kind(f) == 'cut' and step(f) == t]):.3f}" for t in range(half, 2 * half)) + " |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("out", type=Path)
    m.add_argument("--n", type=int, default=50)
    m.add_argument("--frames", type=int, default=24)
    m.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("run_dir", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("masks", type=Path)
    r.add_argument("--single", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("models", nargs="+")
    a = ap.parse_args()
    {"make": make, "run": run, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
