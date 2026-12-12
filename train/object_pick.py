"""usage (from kirinuki/): object_pick.py -> ../.cache/kirinuki/x19/objects.tsv (mask_zip, mask_png, image_id, class, box) and x19/oi_ids.txt"""
import csv, random
from collections import defaultdict
names = {r[0]: r[1] for r in csv.reader(open("data/openimages/class-descriptions-boxable.csv"))}
want = {"Bottle", "Mobile phone", "Mug", "Coffee cup", "Book", "Remote control", "Banana", "Apple", "Toy", "Teddy bear",
        "Ball", "Pen", "Tablet computer", "Camera", "Drink", "Doughnut", "Spoon"}
by = defaultdict(list)
for r in csv.DictReader(open("data/openimages/test-annotations-object-segmentation.csv")):
    n = names.get(r["LabelName"])
    if n not in want: continue
    x0, x1, y0, y1 = (float(r[k]) for k in ("BoxXMin", "BoxXMax", "BoxYMin", "BoxYMax"))
    if x0 > 0.01 and y0 > 0.01 and x1 < 0.99 and y1 < 0.99 and 0.02 < (x1 - x0) * (y1 - y0) < 0.6:
        by[n].append((f"test-masks-{r['MaskPath'][0]}.zip", r["MaskPath"], r["ImageID"], n, x0, x1, y0, y1))
rng = random.Random(0); rows = []
for n in sorted(by):
    rng.shuffle(by[n]); rows += by[n][:150]
with open("../.cache/kirinuki/x19/objects.tsv", "w") as f:
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
ids = sorted({r[2] for r in rows})
open("../.cache/kirinuki/x19/oi_ids.txt", "w").write("\n".join(ids) + "\n")
print(len(rows), "masks", len(ids), "images")
