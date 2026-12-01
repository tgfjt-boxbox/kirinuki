import os
from pathlib import Path
import numpy as np
from PIL import Image
DATA = Path("../.cache/train-data"); EP = Path("data/easyportrait_train")
h = DATA / "hagrid_teacher_e8zgg4k"
if not h.exists():
    os.symlink("hagrid_teacher_e8zgg", h)
out = DATA / "ep_train_teacher_e8zgg4k"; out.mkdir(exist_ok=True)
ids = (EP / "ids_4000.txt").read_text().split()
for i in ids:
    person = (np.array(Image.open(EP / "masks" / f"{i}.png")) > 0).astype(np.uint8) * 255
    assert Image.open(EP / "images" / f"{i}.jpg").size == person.shape[::-1], i
    Image.fromarray(np.stack([person] * 3, -1)).save(out / f"{i}.png")
same = sum((np.array(Image.open(out / f"{i}.png")) == np.array(Image.open(DATA / "ep_train_teacher_e8z2gt" / f"{i}.png"))).all() for i in ids[:1000])
print(len(ids), "written; first 1000 identical to e8z2gt:", same)
