"""usage (from kirinuki/): PYTHONPATH=train .venv/bin/python bench/results/2026-12-25-npm-video-gated/seq_masks.py MODEL.tflite FRAMES IDS OUT [--keep IDS] [--threads N]

Run a video model (4 input channels, the last one its own last output) as it is shipped over FRAMES/ID.jpg in the order of
IDS, starting each video (the id before its last "_") with an empty last output. Writes OUT/ID.png, or only the ids in --keep."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tflite_gate import input_shape
from tflite_torch import TFLiteModule


def run(ids):
    net, last = TFLiteModule(args.model).eval(), torch.zeros(1, SIZE, SIZE, 1)
    for i in ids:
        frame = Image.open(args.frames / f"{i}.jpg").convert("RGB").resize((640, 480), Image.BILINEAR).resize((SIZE, SIZE), Image.BILINEAR)
        rgb = torch.from_numpy(np.asarray(frame, np.float32)[None] / 255)
        with torch.no_grad():
            last = net(torch.cat([rgb, last], -1))
        if i in keep:
            Image.fromarray(np.round(last[0, ..., 0].numpy() * 255).astype(np.uint8)).save(args.out / f"{i}.png")


ap = argparse.ArgumentParser()
for name in ("model", "frames", "ids", "out"):
    ap.add_argument(name, type=Path)
ap.add_argument("--keep", type=Path)
ap.add_argument("--threads", type=int, default=5)
args = ap.parse_args()
_, SIZE, _, channels = input_shape(args.model)
assert channels == 4, f"{args.model} takes {channels} channels, not the video model's 4"
torch.set_num_threads(1)
args.out.mkdir(parents=True, exist_ok=True)
order = args.ids.read_text().split()
keep = set((args.keep or args.ids).read_text().split())
videos = sorted((list(v) for _, v in groupby(order, lambda i: i.rsplit("_", 1)[0])), key=len, reverse=True)
with ThreadPoolExecutor(args.threads) as pool:
    list(pool.map(run, videos))
