"""Write ignore masks so real photos teach only the background far from the person (#350).

For each listed id, the ignore region is the teacher's person (probability >= 0.5) and its hand boxes, grown by
--grow pixels of the 640-wide frame. run.py --ignore-region then puts no loss there, so the student learns from the
real photo only that its background is not a person, and learns people, hands and fingers from the generated frames.

usage (from kirinuki/): .venv/bin/python -I train/ignore_person.py IDS [--teacher teacher_zr75] [--grow 16]
reads .cache/train-data/commons_<teacher>/<id>.png and commons_<teacher>_box/<id>.png and writes
.cache/train-data/commons_<teacher>_ignore/<id>.png (255 = no loss).
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DATA = Path(__file__).resolve().parents[2] / ".cache/train-data"
COARSE = 4


def ignore_region(person, box, grow):
    """Boolean HxW: person or box, grown by `grow` pixels (a square max filter on a 1/COARSE grid)."""
    h, w = person.shape
    m = Image.fromarray(((person >= 128) | (box >= 128)).astype(np.uint8) * 255)
    small = m.resize((w // COARSE, h // COARSE), Image.BOX).point(lambda v: 255 if v else 0)
    k = 2 * -(-grow // COARSE) + 1
    return np.asarray(small.filter(ImageFilter.MaxFilter(k)).resize((w, h), Image.NEAREST)) >= 128


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids", type=Path)
    p.add_argument("--teacher", default="teacher_zr75")
    p.add_argument("--grow", type=int, default=16)
    args = p.parse_args()
    src, boxes = DATA / f"commons_{args.teacher}", DATA / f"commons_{args.teacher}_box"
    out = DATA / f"commons_{args.teacher}_ignore"
    out.mkdir(exist_ok=True)
    shares = []
    for i in args.ids.read_text().split():
        person = np.asarray(Image.open(src / f"{i}.png").convert("L"))
        box = np.asarray(Image.open(boxes / f"{i}.png").convert("L").resize(person.shape[::-1], Image.NEAREST))
        r = ignore_region(person, box, args.grow)
        Image.fromarray(r.astype(np.uint8) * 255).save(out / f"{i}.png")
        shares.append(r.mean())
    print(f"wrote {len(shares)} to {out}, ignored share mean {np.mean(shares):.3f} q10/50/90 "
          + "/".join(f"{q:.3f}" for q in np.quantile(shares, [.1, .5, .9])))


if __name__ == "__main__":
    main()
