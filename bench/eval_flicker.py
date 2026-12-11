"""How much a segmenter's outline flickers from frame to frame where the person did not move.

usage: .venv/bin/python bench/eval_flicker.py set SRC_GT_DIR OUT_DIR --videos a,b [--frames 300]
       .venv/bin/python bench/eval_flicker.py score GT_DIR OUT_JSON --masks NAME=DIR ... [--ref NAME]

set writes OUT_DIR/index.tsv and links OUT_DIR/{frames,alpha}/<id> to the first --frames consecutive frames of each video
in SRC_GT_DIR (the layout greenscreen_gt.py writes, with every frame), so bench/browser/greenscreen_masks.html can write
masks for them.

score reads masks as eval_greenscreen.py --masks does (8-bit person confidence PNGs named <id>.png) and reports per model
and video, at 640x480 with masks and alpha cut at 0.5:
  false_flicker  per-mille pixels whose mask changes between consecutive frames while the alpha does not, averaged over
                 frame pairs. A model that is right on both frames scores 0, so it counts the errors that move
  flips          per-mille pixels whose mask changes at all, for scale: the alpha itself changes this much where the
                 person moves
  iou            mean person IoU over the frames
With --ref, each other model also gets its false_flicker minus the reference's, paired by frame pair, with a standard
error over BLOCK-pair blocks: neighbouring frame pairs are correlated, so a per-pair error would be too small.
Prints a markdown table and writes everything to OUT_JSON.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = (640, 480)
BLOCK = 30


def make_set(src, out, videos, frames):
    rows = [line.split("\t") for line in (src / "index.tsv").read_text().split("\n")[1:] if line]
    for d in ("frames", "alpha"):
        (out / d).mkdir(parents=True, exist_ok=True)
    lines = ["id\tvideo\tframe"]
    for v in videos:
        ids = sorted((int(r[2]), r[0]) for r in rows if r[1] == v)[:frames]
        assert [t for t, _ in ids] == list(range(ids[0][0], ids[0][0] + len(ids))), f"{v}: frames are not consecutive"
        for t, i in ids:
            for d, ext in (("frames", "jpg"), ("alpha", "png")):
                link = out / d / f"{i}.{ext}"
                link.unlink(missing_ok=True)
                link.symlink_to((src / d / f"{i}.{ext}").resolve())
            lines.append(f"{i}\t{v}\t{t}")
    (out / "index.tsv").write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} frames from {len(videos)} videos in {out}")


def cut(path):
    return np.asarray(Image.open(path).convert("L").resize(SIZE, Image.BILINEAR)) >= 128


def per_pair(masks, alpha):
    false = [((masks[t] != masks[t - 1]) & (alpha[t] == alpha[t - 1])).mean() * 1000 for t in range(1, len(masks))]
    flips = [(masks[t] != masks[t - 1]).mean() * 1000 for t in range(1, len(masks))]
    return np.array(false), np.array(flips)


def score(gt_dir, out, masks, ref):
    rows = [line.split("\t") for line in (gt_dir / "index.tsv").read_text().split("\n")[1:] if line]
    videos = defaultdict(list)
    for i, v, t in rows:
        videos[v].append((int(t), i))
    res, pairs = defaultdict(dict), defaultdict(list)
    for v, frames in sorted(videos.items()):
        ids = [i for _, i in sorted(frames)]
        alpha = [cut(gt_dir / "alpha" / f"{i}.png") for i in ids]
        for name, d in masks:
            m = [cut(d / f"{i}.png") for i in ids]
            false, flips = per_pair(m, alpha)
            iou = np.mean([(a & b).sum() / max((a | b).sum(), 1) for a, b in zip(m, alpha)])
            res[name][v] = {"frames": len(ids), "false_flicker": float(false.mean()), "flips": float(flips.mean()), "iou": float(iou)}
            pairs[name].append(false)
    for name in res:
        res[name]["all"] = {k: float(np.mean([r[k] for v, r in res[name].items() if v != "all"])) for k in ("false_flicker", "flips", "iou")}
        if ref and name != ref:
            blocks = np.array([(p - q)[k:k + BLOCK].mean() for p, q in zip(pairs[name], pairs[ref]) for k in range(0, len(p), BLOCK)])
            res[name]["all"][f"false_flicker_minus_{ref}"] = float(blocks.mean())
            res[name]["all"]["se"] = float(blocks.std(ddof=1) / np.sqrt(len(blocks)))
            res[name]["all"]["blocks_lower"] = float(np.mean(blocks < 0))
    out.write_text(json.dumps(res, indent=1))
    print("| model | video | false_flicker (‰) | flips (‰) | iou |\n| --- | --- | --- | --- | --- |")
    for name, r in res.items():
        for v, s in r.items():
            print(f"| {name} | {v} | {s['false_flicker']:.2f} | {s['flips']:.2f} | {s['iou']:.4f} |")
    for name, r in res.items():
        if "se" in r["all"]:
            a = r["all"]
            print(f"{name} - {ref}: {a[f'false_flicker_minus_{ref}']:+.2f} ‰ (se {a['se']:.2f}, {a['blocks_lower']:.0%} of blocks lower)")


def name_dir(s):
    name, d = s.split("=", 1)
    return name, Path(d)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("set")
    s.add_argument("src", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--videos", required=True)
    s.add_argument("--frames", type=int, default=300)
    c = sub.add_parser("score")
    c.add_argument("gt_dir", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--masks", type=name_dir, action="append", required=True)
    c.add_argument("--ref")
    a = p.parse_args()
    if a.cmd == "set":
        make_set(a.src, a.out, a.videos.split(","), a.frames)
    else:
        assert a.ref is None or a.ref in dict(a.masks), f"--ref {a.ref} is not one of the --masks"
        score(a.gt_dir, a.out, a.masks, a.ref)


if __name__ == "__main__":
    main()
