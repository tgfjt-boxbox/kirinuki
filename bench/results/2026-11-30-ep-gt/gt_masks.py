"""Build the teacher_e8z2gt mask set: HaGRID keeps the teacher_e8z2 masks, EP train uses its ground truth (class > 0 is person).
usage: .venv/bin/python -I bench/results/2026-11-30-ep-gt/gt_masks.py
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image

KIRINUKI = Path(__file__).resolve().parents[3]
DATA = KIRINUKI.parent / ".cache/train-data"
EP = KIRINUKI / "data/easyportrait_train"

hagrid = DATA / "hagrid_teacher_e8z2gt"
if not hagrid.exists():
    os.symlink("hagrid_teacher_e8z2", hagrid)

out = DATA / "ep_train_teacher_e8z2gt"
out.mkdir(exist_ok=True)
ids = (EP / "ids_1000.txt").read_text().split()
for i in ids:
    person = (np.array(Image.open(EP / "masks" / f"{i}.png")) > 0).astype(np.uint8) * 255
    teacher = Image.open(DATA / "ep_train_teacher_e8z2" / f"{i}.png")
    assert teacher.size == person.shape[::-1], (i, teacher.size, person.shape)
    Image.fromarray(np.stack([person] * 3, -1)).save(out / f"{i}.png")
print(f"wrote {len(ids)} ground-truth masks to {out}; hagrid -> {os.readlink(hagrid)}")
