"""Write a still image as a short Y4M clip for Chrome's fake camera.

usage: .venv/bin/python bench/browser/png_to_y4m.py IN.png OUT.y4m [--width 640] [--height 480] [--frames 30]
Chrome plays OUT.y4m in a loop with --use-fake-device-for-media-stream --use-file-for-fake-video-capture=OUT.y4m, so the demo's
selftest sees a person; the default fake camera shows none. The image is scaled to cover the frame and cropped at the center.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--frames", type=int, default=30)
    args = p.parse_args()
    img = Image.open(args.src).convert("RGB")
    s = max(args.width / img.width, args.height / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    left, top = (img.width - args.width) // 2, (img.height - args.height) // 2
    ycc = img.crop((left, top, left + args.width, top + args.height)).convert("YCbCr")
    y, cb, cr = (np.asarray(c) for c in ycc.split())
    half = lambda c: c.reshape(args.height // 2, 2, args.width // 2, 2).mean(axis=(1, 3)).round().astype(np.uint8)
    frame = b"FRAME\n" + y.tobytes() + half(cb).tobytes() + half(cr).tobytes()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(f"YUV4MPEG2 W{args.width} H{args.height} F30:1 Ip A1:1 C420jpeg\n".encode() + frame * args.frames)


if __name__ == "__main__":
    main()
