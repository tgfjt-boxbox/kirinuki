"""Cut a 3:4 portrait window about the person from labelled frames, the framing of a phone selfie (#363).
usage (from kirinuki/): .venv/bin/python -I train/crop_person.py IDS OUT_IDS
For each id of commons_frames (labelled by train/teacher.py), writes n<id> beside it: the frame, its zr75 label and its hand boxes,
cropped alike. The window depends only on the id. An image whose person fills under 25% or over 80% of the window is skipped."""
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parents[2] / ".cache/train-data"
FRAMES, LABELS, BOXES = DATA / "commons_frames", DATA / "commons_teacher_zr75", DATA / "commons_teacher_zr75_box"


def window(person, rng):
    """x0, y0, x1, y1 of a 3:4 window centred on the head, with some headroom"""
    height, width = person.shape
    top = np.nonzero(person.any(1))[0][0]
    head_x = np.nonzero(person[top:top + max(1, (height - top) // 4)])[1].mean()
    h = min(height, width * 4 / 3) * rng.uniform(.8, 1)
    w = h * .75
    x = float(np.clip(head_x - w / 2 + rng.uniform(-.06, .06) * w, 0, width - w))
    y = float(np.clip(top - rng.uniform(.05, .25) * h, 0, height - h))
    return tuple(round(v) for v in (x, y, x + w, y + h))


def crop(ident):
    label = Image.open(LABELS / f"{ident}.png").convert("L")
    person = np.asarray(label) > 127
    if not person.any():
        return None
    box = window(person, random.Random(ident))
    if box[2] - box[0] < 180 or not .25 < (np.asarray(label.crop(box)) > 127).mean() < .8:
        return None
    name = f"n{ident}"
    Image.open(FRAMES / f"{ident}.jpg").convert("RGB").crop(box).save(FRAMES / f"{name}.jpg", quality=94)
    label.crop(box).save(LABELS / f"{name}.png")
    Image.open(BOXES / f"{ident}.png").crop(box).save(BOXES / f"{name}.png")
    return name


if __name__ == "__main__":
    ids = Path(sys.argv[1]).read_text().split()
    with ThreadPoolExecutor(8) as ex:
        names = [n for n in ex.map(crop, ids) if n]
    Path(sys.argv[2]).write_text("\n".join(names) + "\n")
    print(len(names), "of", len(ids), "cropped")
