"""usage (from kirinuki/): PYTHONPATH=train:bench .venv/bin/python bench/results/2026-12-25-npm-gated/score.py MODEL.tflite [--gs DIR] [--threads N]

Score one selfie_segmenter-shaped tflite as it is shipped: person IoU on the 4,000 EasyPortrait test images with the person's pixels it
misses and the background it adds (both over the person's area), and the share of
fingers kept on HaGRID v1 peace_300 and palm_300 (finger_core.py). --gs DIR adds the share of green-screen frames under
IoU 0.95, from DIR/index.tsv, DIR/frames and DIR/alpha (not published). Prints one JSON line.
Images are resized to the model's input with PIL's bilinear filter, and the 8-bit mask back to the image, as train/predict.py does.
A video model (4 input channels, the last one its own last output) gets an empty last output, as on a first frame."""
import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mediapipe as mp
import numpy as np
import torch
from PIL import Image

import finger_core
from cutout import to_640x480
from tflite_gate import input_shape
from tflite_torch import TFLiteModule

EP, HAGRID, VGA = Path("data/easyportrait"), Path("data/hagrid_v1"), (640, 480)
HAND_VIDEOS = ("30sec-hands", "hands-motion", "hands-near-far", "hands-shapes")
local = threading.local()


def person(image):
    if not hasattr(local, "net"):
        local.net = TFLiteModule(args.model).eval()
    x = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), np.float32)[None] / 255
    x = np.pad(x, ((0, 0), (0, 0), (0, 0), (0, CHANNELS - 3)))
    with torch.no_grad():
        p = local.net(torch.from_numpy(x))[0, ..., 0].numpy()
    return np.asarray(Image.fromarray(np.round(p * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)) / 255 >= .5


def overlap(image, truth):
    """IoU, missed share and added share of the person's area"""
    m, area = person(image), max(np.count_nonzero(truth), 1)
    both = np.count_nonzero(m & truth)
    return both / max(np.count_nonzero(m | truth), 1), 1 - both / area, np.count_nonzero(m & ~truth) / area


def easyportrait(i):
    return overlap(Image.open(EP / f"images/{i}.jpg").convert("RGB"), np.asarray(Image.open(EP / f"test/{i}.png")) > 0)


def green(i):
    alpha = Image.open(args.gs / f"alpha/{i}.png").convert("L").resize(VGA, Image.BILINEAR)
    return overlap(Image.open(args.gs / f"frames/{i}.jpg").convert("RGB").resize(VGA, Image.BILINEAR), np.asarray(alpha) >= 128)


def fingers(name):
    """(image, core) for every finger HandLandmarker finds; it is not thread-safe, so it runs before the pool"""
    detector = finger_core.landmarker()
    for line in (HAGRID / f"{name}.txt").read_text().split():
        image = to_640x480(Image.open(HAGRID / line).convert("RGB"))
        found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(image))).hand_landmarks
        yield image, [c for lm in found for *_, c in finger_core.cores(finger_core.from_landmarks(lm)) if c.any()]


def kept(item):
    image, cores = item
    m = person(image)
    return [bool(m[c].mean() >= finger_core.KEPT) for c in cores]


def main():
    out = {"sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(), "bytes": args.model.stat().st_size}
    with ThreadPoolExecutor(args.threads) as pool:
        e, missed, added = np.array(list(pool.map(easyportrait, (EP / "ids_all.txt").read_text().split()))).T
        out["easyportrait"] = {"images": len(e), "iou": round(float(e.mean()), 4), "se": round(float(e.std() / len(e) ** .5), 4),
                               "missed": round(float(missed.mean()), 4), "added": round(float(added.mean()), 4),
                               "images_missing_over_5pct": int((missed > .05).sum())}
        for name in ("peace_300", "palm_300"):
            k = [x for r in pool.map(kept, list(fingers(name))) for x in r]
            out[name] = {"fingers": len(k), "kept": round(float(np.mean(k)), 4)}
        if args.gs:
            ids = [l.split("\t")[0] for l in (args.gs / "index.tsv").read_text().splitlines()[1:] if l]
            low = np.array(list(pool.map(green, ids)))[:, 0] < .95
            hand = np.array([i.rsplit("_", 1)[0] in HAND_VIDEOS for i in ids])
            out["gs_hands"], out["gs_all"] = ({"frames": len(v), "under_095": int(v.sum())} for v in (low[hand], low))
    print(json.dumps(out))


ap = argparse.ArgumentParser()
ap.add_argument("model", type=Path)
ap.add_argument("--gs", type=Path)
ap.add_argument("--threads", type=int, default=5)
args = ap.parse_args()
_, SIZE, _, CHANNELS = input_shape(args.model)
torch.set_num_threads(1)
main()
