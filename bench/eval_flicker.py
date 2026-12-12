"""How much a segmenter's outline flickers from frame to frame where the person did not move.

usage: .venv/bin/python bench/eval_flicker.py set SRC_GT_DIR OUT_DIR --videos a,b [--frames 300]
       .venv/bin/python bench/eval_flicker.py video OUT_DIR --clip NAME=VIDEO_FILE ... [--frames 300]
       .venv/bin/python bench/eval_flicker.py score SET_DIR OUT_JSON --masks NAME=DIR ... [--ref NAME]

set writes OUT_DIR/index.tsv and links OUT_DIR/{frames,alpha}/<id> to the first --frames consecutive frames of each video
in SRC_GT_DIR (the layout greenscreen_gt.py writes, with every frame), so bench/browser/greenscreen_masks.html can write
masks for them.

video does the same for videos without a ground truth: it writes --frames consecutive frames from the middle of each
VIDEO_FILE to OUT_DIR/frames, cropped to 4:3 around the centre and resized to 640x480, as the camera in practice gives.

score reads masks as eval_greenscreen.py --masks does (8-bit person confidence PNGs named <id>.png) and reports per model
and video, at 640x480 with masks and alpha cut at 0.5:
  still_flicker  per-mille pixels whose mask changes between consecutive frames while the frame itself does not (the
                 blurred luma moves by less than STILL levels of 255). Needs no ground truth, so any video works. It sees
                 only the part of the flicker away from motion: on the green-screen set it is about a third of
                 false_flicker, with the same ranking per video (#259)
When SET_DIR has alpha/ (the set layout), also:
  false_flicker  per-mille pixels whose mask changes between consecutive frames while the alpha does not, averaged over
                 frame pairs. A model that is right on both frames scores 0, so it counts the errors that move
  flips          per-mille pixels whose mask changes at all, for scale: the alpha itself changes this much where the
                 person moves
  iou            mean person IoU over the frames
With --ref, each other model also gets each flicker minus the reference's, paired by frame pair, with a standard
error over BLOCK-pair blocks: neighbouring frame pairs are correlated, so a per-pair error would be too small.
Prints a markdown table and writes everything to OUT_JSON.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SIZE = (640, 480)
BLOCK = 30
STILL = 4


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


def make_video_set(out, clips, frames):
    import cv2

    (out / "frames").mkdir(parents=True, exist_ok=True)
    lines = ["id\tvideo\tframe"]
    for name, path in clips:
        cap = cv2.VideoCapture(str(path))
        start = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2 - frames // 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for t in range(start, start + frames):
            ok, img = cap.read()
            assert ok, f"{path}: could not read frame {t}"
            h, w = img.shape[:2]
            cw, ch = min(w, h * 4 // 3), min(h, w * 3 // 4)
            x, y = (w - cw) // 2, (h - ch) // 2
            img = cv2.resize(img[y:y + ch, x:x + cw], SIZE, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / "frames" / f"{name}_{t:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines.append(f"{name}_{t:05d}\t{name}\t{t}")
    (out / "index.tsv").write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} frames from {len(clips)} videos in {out}")


def cut(path):
    return np.asarray(Image.open(path).convert("L").resize(SIZE, Image.BILINEAR)) >= 128


def luma(path):
    return np.asarray(Image.open(path).convert("L").resize(SIZE, Image.BILINEAR).filter(ImageFilter.BoxBlur(2)), dtype=np.int16)


def per_pair(masks, still, alpha):
    flip = [masks[t] != masks[t - 1] for t in range(1, len(masks))]
    out = {
        "still_flicker": np.array([(f & s).mean() * 1000 for f, s in zip(flip, still)]),
        "flips": np.array([f.mean() * 1000 for f in flip]),
    }
    if alpha:
        out["false_flicker"] = np.array([(f & (alpha[t + 1] == alpha[t])).mean() * 1000 for t, f in enumerate(flip)])
    return out


def score(gt_dir, out, masks, ref):
    rows = [line.split("\t") for line in (gt_dir / "index.tsv").read_text().split("\n")[1:] if line]
    has_alpha = (gt_dir / "alpha").is_dir()
    keys = ("still_flicker", "false_flicker", "flips", "iou") if has_alpha else ("still_flicker", "flips")
    flickers = [k for k in keys if k.endswith("flicker")]
    videos = defaultdict(list)
    for i, v, t in rows:
        videos[v].append((int(t), i))
    res, pairs = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for v, frames in sorted(videos.items()):
        ids = [i for _, i in sorted(frames)]
        y = [luma(gt_dir / "frames" / f"{i}.jpg") for i in ids]
        still = [np.abs(y[t] - y[t - 1]) < STILL for t in range(1, len(ids))]
        alpha = [cut(gt_dir / "alpha" / f"{i}.png") for i in ids] if has_alpha else None
        for name, d in masks:
            m = [cut(d / f"{i}.png") for i in ids]
            per = per_pair(m, still, alpha)
            res[name][v] = {"frames": len(ids), **{k: float(a.mean()) for k, a in per.items()}}
            if has_alpha:
                res[name][v]["iou"] = float(np.mean([(a & b).sum() / max((a | b).sum(), 1) for a, b in zip(m, alpha)]))
            for k in flickers:
                pairs[name][k].append(per[k])
    for name in res:
        res[name]["all"] = {k: float(np.mean([r[k] for v, r in res[name].items() if v != "all"])) for k in keys}
        if ref and name != ref:
            for k in flickers:
                blocks = np.array([(p - q)[j:j + BLOCK].mean() for p, q in zip(pairs[name][k], pairs[ref][k]) for j in range(0, len(p), BLOCK)])
                res[name]["all"][f"{k}_minus_{ref}"] = {
                    "mean": float(blocks.mean()),
                    "se": float(blocks.std(ddof=1) / np.sqrt(len(blocks))),
                    "blocks_lower": float(np.mean(blocks < 0)),
                }
    out.write_text(json.dumps(res, indent=1))
    print("| model | video | " + " | ".join(keys) + " |\n| --- | --- |" + " --- |" * len(keys))
    for name, r in res.items():
        for v, s in r.items():
            print(f"| {name} | {v} | " + " | ".join(f"{s[k]:.4f}" if k == "iou" else f"{s[k]:.2f}" for k in keys) + " |")
    for name, r in res.items():
        for k in flickers:
            d = r["all"].get(f"{k}_minus_{ref}")
            if d:
                print(f"{name} - {ref} {k}: {d['mean']:+.2f} ‰ (se {d['se']:.2f}, {d['blocks_lower']:.0%} of blocks lower)")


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
    v = sub.add_parser("video")
    v.add_argument("out", type=Path)
    v.add_argument("--clip", type=name_dir, action="append", required=True)
    v.add_argument("--frames", type=int, default=300)
    c = sub.add_parser("score")
    c.add_argument("gt_dir", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--masks", type=name_dir, action="append", required=True)
    c.add_argument("--ref")
    a = p.parse_args()
    if a.cmd == "set":
        make_set(a.src, a.out, a.videos.split(","), a.frames)
    elif a.cmd == "video":
        make_video_set(a.out, a.clip, a.frames)
    else:
        assert a.ref is None or a.ref in dict(a.masks), f"--ref {a.ref} is not one of the --masks"
        score(a.gt_dir, a.out, a.masks, a.ref)


if __name__ == "__main__":
    main()
