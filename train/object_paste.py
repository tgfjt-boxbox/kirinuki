"""Paste one Open Images object (x19/objects.tsv) in front of an EasyPortrait person, partly over the background.
Target = max(person teacher, object alpha). OUT_BOX gets the object's bounding box grown 1.2x, for --box-weight (#267).
Objects come from train/object_pick.py; their images from s3.amazonaws.com/open-images-dataset/test/<id>.jpg in x19/oi/.
usage (from kirinuki/): object_paste.py OUT_FRAMES OUT_TEACHER OUT_IDS N SEED [OUT_BOX]"""
import io, math, random, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

S = 384
X = Path("../.cache/kirinuki/x19")
out_f, out_t, out_l = map(Path, sys.argv[1:4]); n, rng = int(sys.argv[4]), random.Random(int(sys.argv[5]))
out_b = Path(sys.argv[6]) if len(sys.argv) > 6 else None
if out_b: out_b.mkdir(parents=True, exist_ok=True)
out_f.mkdir(parents=True, exist_ok=True); out_t.mkdir(parents=True, exist_ok=True)
zips = {}
objs = []
for line in (X / "objects.tsv").read_text().split("\n"):
    if not line: continue
    z, mp, iid, cls = line.split("\t")[:4]
    zf = zips.setdefault(z, zipfile.ZipFile(f"data/openimages/test-masks/{z}"))
    img = Image.open(X / "oi" / f"{iid}.jpg").convert("RGB")
    m = np.asarray(Image.open(io.BytesIO(zf.read(mp))).convert("L").resize(img.size, Image.BILINEAR)) >= 128
    ys, xs = np.nonzero(m)
    if len(xs) == 0: continue
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if min(x1 - x0, y1 - y0) < 40 or m[y0:y1, x0:x1].mean() < 0.25: continue
    rgba = img.crop((x0, y0, x1, y1)); rgba.putalpha(Image.fromarray((m[y0:y1, x0:x1] * 255).astype(np.uint8)))
    objs.append((cls, rgba))
print(len(objs), "objects", flush=True)

ids = Path("data/easyportrait_train/ids_4000.txt").read_text().split()
rng.shuffle(ids); kept = []
for pid in ids:
    if len(kept) >= n: break
    bg = Image.open(Path("data/easyportrait_train/images") / f"{pid}.jpg").convert("RGB").resize((S, S), Image.BILINEAR)
    target = np.asarray(Image.open(Path("../.cache/train-data/ep_train_teacher_e8z4k") / f"{pid}.png").convert("L").resize((S, S), Image.BILINEAR))
    person = target >= 128
    cls, o = rng.choice(objs)
    if rng.random() < 0.5: o = o.transpose(Image.FLIP_LEFT_RIGHT)
    k = rng.uniform(0.2, 0.6) * S / max(o.size)
    o = o.resize((max(1, round(o.width * k)), max(1, round(o.height * k))), Image.BILINEAR).rotate(rng.uniform(-25, 25), Image.BILINEAR, expand=True)
    for _ in range(20):
        x = round(rng.uniform(0.1, 0.9) * S - o.width / 2); y = round(rng.uniform(0.6, 1.2) * S - o.height)
        layer = Image.new("RGBA", (S, S), (0, 0, 0, 0)); layer.paste(o, (x, y))
        a = np.asarray(layer.getchannel("A")).astype(np.float32) / 255
        if a.sum() < 0.01 * S * S: continue
        ov = (a * person).sum() / a.sum()
        if 0.15 <= ov <= 0.85: break
    else:
        continue
    bg.paste(layer, (0, 0), layer)
    stem = f"oq_{pid}"
    bg.save(out_f / f"{stem}.jpg", quality=95)
    Image.fromarray(np.maximum(target, np.round(a * 255).astype(np.uint8))).save(out_t / f"{stem}.png")
    if out_b:
        ys, xs = np.nonzero(a > 0.5); b = np.zeros((S, S), np.uint8)
        cx, cy, w, h = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, (xs.max() - xs.min()) * 0.6, (ys.max() - ys.min()) * 0.6
        b[max(0, int(cy - h)):int(cy + h) + 1, max(0, int(cx - w)):int(cx + w) + 1] = 255
        Image.fromarray(b).save(out_b / f"{stem}.png")
    kept.append(stem)
out_l.write_text("\n".join(kept) + "\n")
print(len(kept), "pastes", flush=True)
