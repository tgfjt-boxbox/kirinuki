"""Fetch CC0 photos of one person from PD12M (Spawning/PD12M on Hugging Face) as training images.
Only rows whose own image licence is CC0 and whose source is Wikimedia Commons are used. PD12M's metadata is
CDLA-Permissive-2.0, which puts no condition on trained models (its section 3.1). CC0 does not waive likeness rights,
so the images and masks stay local.

The training list of #363 is data/pd12m/train_8465.tsv: `fetch_pd12m.py get data/pd12m/train_8465.tsv` fetches it.

usage: fetch_pd12m.py list RANKED.jsonl             filter the 125 metadata shards (2.4 GB read, needs pyarrow) and rank
                                                    the captions by indoor and camera-facing words
       fetch_pd12m.py get RANKED.jsonl START END    download that rank range, long side 640
       .venv/bin/python -I scripts/fetch_pd12m.py pick RANKED.jsonl   write data/pd12m/picked.tsv (id, url): framing like
                                                    a webcam or selfie, colour, not a near-duplicate of a better rank
       fetch_pd12m.py get LIST.tsv                  download exactly the images of a picked list
Images go to .cache/train-out/gen/pd12m/q<id>.jpg, where train/teacher.py pd12m K N labels them. Then train/crop_person.py cuts
the ids q<id> to nq<id>, train/adjudicate.py corrects the labels of the cut ids, and train/run.py trains on commons:IDS."""
import http.client
import io
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / ".cache/train-out/gen/pd12m"
PICKED = ROOT / "data/pd12m/picked.tsv"
META = "https://huggingface.co/datasets/Spawning/PD12M/resolve/main/metadata/pd12m.{:03d}.parquet"
PERSON = re.compile(r"\b(man|woman|person|girl|boy|lady|guy)\b", re.I)
NOT_WANTED = re.compile(
    r"painting|drawing|black and white|black-and-white|sepia|monochrome|illustration|statue|sculpture|engraving|etching|sketch|"
    r"vintage|old photo|poster|\bprint|stamp|coin|medal\b|\bbust|figurine|lithograph|book cover|manuscript|carving|daguerre|"
    r"mural|cartoon|century|miniature|antique|tapestry|stained|doll|mannequin|photo frame|framed|paper with|text on|newspaper|"
    r"magazine|card|crowd|group of|people|two (men|women|girls|boys)|men and|mushroom|insect|flower|plant|bird|fish|naked|nude|"
    r"podium|horse|bicycle|car\b|road|street|field|mountain|beach|sea\b|river|forest|trees?\b|grass|snow|sky|stage|uniform|race|"
    r"running|ball\b", re.I)
STRONG = re.compile(r"selfie|webcam|laptop|headphones|looking (directly )?(at|into) the camera|couch|sofa|living room|bedroom|"
                    r"kitchen|curtain|bookshel|hoodie|t-shirt", re.I)
INDOOR = re.compile(r"laptop|computer|desk|couch|sofa|living room|bedroom|kitchen|curtain|\broom\b|office|indoor|selfie|"
                    r"headphones|webcam|smil|looking (directly )?(at|into) the camera|in front of a (\w+ )?(wall|door|window|curtain)|"
                    r"bookshel|shelf|ceiling|lamp|spectacles|glasses|t-shirt|hoodie|sweater|shirt", re.I)


def words(pattern, text):
    return len({m.group(0).lower() for m in pattern.finditer(text)})


def shard_rows(k):
    import pyarrow.parquet as pq
    with urllib.request.urlopen(META.format(k), timeout=300) as r:
        table = pq.read_table(io.BytesIO(r.read()))
    return [x for x in table.to_pylist()
            if x["license"] and "publicdomain/zero/1.0" in x["license"] and x["source"] == "Wikimedia Commons"
            and PERSON.search(x["caption"]) and not NOT_WANTED.search(x["caption"])]


def list_rows(out):
    with ThreadPoolExecutor(6) as ex:
        rows = [x for shard in ex.map(shard_rows, range(125)) for x in shard]
    random.Random(0).shuffle(rows)
    rows.sort(key=lambda x: -(2 * words(STRONG, x["caption"]) + words(INDOOR, x["caption"])))
    Path(out).write_text("".join(json.dumps({"id": x["id"][:12], "url": x["url"], "caption": x["caption"]}) + "\n" for x in rows))
    print(len(rows), "rows")


def read_list(path):
    if path.endswith(".tsv"):
        return [tuple(line.split("\t")) for line in Path(path).read_text().splitlines()]
    return [(x["id"][:12], x["url"]) for x in map(json.loads, Path(path).read_text().splitlines())]


def get_one(row):
    from PIL import Image, ImageOps
    ident, url = row
    f = OUT / f"q{ident}.jpg"
    if f.exists():
        return True
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                im = Image.open(io.BytesIO(r.read()))
            im.draft("RGB", (1280, 1280))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((640, 640), Image.LANCZOS)
            tmp = f.with_suffix(".tmp")
            im.save(tmp, "JPEG", quality=92)
            os.replace(tmp, f)
            return True
        except (OSError, http.client.HTTPException):
            time.sleep(1 + attempt)
    return False


def get(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(32) as ex:
        ok = sum(ex.map(get_one, rows))
    print(ok, "of", len(rows), "images present")


def framing(categories):
    """None when the selfie_multiclass category mask (0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other)
    shows one centred person framed as in a video call; otherwise the reason it does not."""
    import cv2
    import numpy as np
    face, person = categories == 3, (categories > 0).mean()
    if not .03 < face.mean() < .35:
        return "face size"
    if not .2 < person < .85:
        return "person size"
    stats = cv2.connectedComponentsWithStats(face.astype(np.uint8))[2][1:]
    if (stats[:, 4] >= .005 * face.size).sum() != 1:
        return "face count"
    if not .25 < np.nonzero(face)[1].mean() / face.shape[1] < .75:
        return "off centre"
    return "bare skin" if (categories == 2).mean() > .2 else None


def pick(rows):
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision
    from PIL import Image
    segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "models/selfie_multiclass_256x256.tflite")), output_category_mask=True))
    kept, layouts, dropped = [], [], {}
    for ident, url in rows:
        f = OUT / f"q{ident}.jpg"
        if not f.exists():
            continue
        im = Image.open(f).convert("RGB")
        reason = framing(np.array(segmenter.segment(mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im))).category_mask.numpy_view()).squeeze())
        if not reason:
            small = np.asarray(im.resize((64, 64))).astype(float)
            layout = small.reshape(16, 4, 16, 4, 3).mean((1, 3))
            if (small.max(2) - small.min(2)).mean() < 14:
                reason = "grey"
            elif layouts and np.abs(np.stack(layouts) - layout).mean((1, 2, 3)).min() < 14:
                reason = "duplicate"
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        layouts.append(layout)
        kept.append(f"{ident}\t{url}\n")
    PICKED.write_text("".join(kept))
    print(len(kept), "picked,", dropped)


def main():
    command, path, *bounds = sys.argv[1:]
    if command == "list":
        list_rows(path)
    elif command == "get":
        get(read_list(path)[slice(*map(int, bounds)) if bounds else slice(None)])
    elif command == "pick":
        pick(read_list(path))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
