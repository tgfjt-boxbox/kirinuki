"""Render the picked hand outlines' images as one HTML page with each model's cutout side by side, for a human to judge by eye.

usage: .venv/bin/python bench/side_by_side.py GT_DIR OUT.html NAME=DIR [NAME=DIR ...]

GT_DIR is a finalized hand-outline set (bench/hand_gt_candidates.py finalize: index.json and <id>.png, the outline
inside the entry's box). Each DIR holds
<image stem>.png person probabilities over the 640x480 frame (resized to it), with `{list}` replaced by the entry's list, as bench/eval_hand_gt.py
reads. Each row is one image: the hand box shown NEAR pixels wide and the whole frame, composited over a flat background
per model, with the picked outline drawn in white. Rows are sorted by how much the last model changes IoU against the
outline inside the hand box relative to the first, largest gain first, so the page opens on the biggest differences.
The page embeds the images; it shows people, so keep it out of the repository.
"""
import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from cutout import ALPHA, BACKGROUND, SIZE, to_640x480
from hand_zoom import HAGRID

NEAR = 360
THUMB = 320


def composite(rgb, prob, outline):
    a = ALPHA(prob)[..., None]
    out = rgb * a + BACKGROUND * (1 - a)
    out[outline] = 255
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def edge(gt):
    img = Image.fromarray((gt * 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.MaxFilter(3))) != np.asarray(img.filter(ImageFilter.MinFilter(3)))


def iou(prob, gt, box):
    x0, y0, x1, y1 = box
    p, g = prob[y0:y1, x0:x1] >= 0.5, gt[y0:y1, x0:x1]
    return (p & g).sum() / max((p | g).sum(), 1)


def uri(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def rows(gt_dir, models):
    for e in json.loads((gt_dir / "index.json").read_text())["masks"]:
        rgb = np.asarray(to_640x480(Image.open(HAGRID / e["image"]).convert("RGB")), dtype=np.float32)
        x0, y0, x1, y1 = e["box"]
        gt = np.zeros(rgb.shape[:2], bool)
        gt[y0:y1, x0:x1] = np.asarray(Image.open(gt_dir / f"{e['id']}.png")) > 0
        probs = {n: np.asarray(Image.open(Path(d.replace("{list}", e["list"])) / f"{Path(e['image']).stem}.png").convert("L").resize(SIZE, Image.BILINEAR), np.float32) / 255
                 for n, d in models}
        yield e, rgb, gt, probs


def cell(img, caption):
    return f'<figure><img src="{uri(img)}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def render(entries):
    body = []
    for gain, e, rgb, gt, probs in entries:
        x0, y0, x1, y1 = e["box"]
        outline = edge(gt)
        whole, near = [], []
        for name, prob in probs.items():
            img = composite(rgb, prob, outline)
            whole.append(cell(img.resize((THUMB, THUMB * 3 // 4)), name))
            near.append(cell(img.crop((x0, y0, x1, y1)).resize((NEAR, NEAR * (y1 - y0) // (x1 - x0)), Image.LANCZOS),
                             f"{name}  IoU {iou(prob, gt, e['box']):.3f}"))
        body.append(f'<section><h2>{html.escape(e["list"])} {html.escape(e["id"])}  {gain:+.3f}</h2>'
                    f'<div>{"".join(near)}</div><div>{"".join(whole)}</div></section>')
    return ('<!doctype html><meta charset="utf-8"><title>side by side</title><style>'
            'body{font:13px sans-serif;margin:16px}section{margin-bottom:28px}div{display:flex;gap:8px;flex-wrap:wrap}'
            'figure{margin:0}figcaption{text-align:center}h2{font-size:14px}</style>'
            '<p>White line: the picked hand outline. Header number: IoU change of the last model over the first inside the hand box.</p>'
            + "".join(body))


def main():
    a = sys.argv[1:]
    if len(a) < 3 or not all("=" in m for m in a[2:]):
        raise SystemExit(__doc__)
    models = [tuple(m.split("=", 1)) for m in a[2:]]
    first, last = models[0][0], models[-1][0]
    entries = [(iou(p[last], gt, e["box"]) - iou(p[first], gt, e["box"]), e, rgb, gt, p) for e, rgb, gt, p in rows(Path(a[0]), models)]
    entries.sort(key=lambda t: -t[0])
    Path(a[1]).write_text(render(entries))
    print(f"wrote {len(entries)} rows to {a[1]}")


if __name__ == "__main__":
    main()
