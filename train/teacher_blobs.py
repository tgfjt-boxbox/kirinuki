"""Drop the background blobs a teacher calls person (#251). Each 8-connected person blob of the teacher mask is dropped when
less than MIN_SHARE of it is person to selfie_segmenter or multiclass (each run at 256 and cut at 0.5), unless it is the
blob with the largest such share, so a small subject both models miss stays. On HaGRID this drops curtains, wallpaper,
fans, shelves, hanging clothes and beds, 0.21% of the teacher's person area.

Reads .cache/train-data/<source>_<SRC>/<stem>.png and writes the same names to <source>_<OUT>/. The other sources' teachers
(.cache/train-data/*_<SRC>) are linked under <OUT> unchanged, so `train/run.py --teacher OUT` reads all of them.
Existing outputs are skipped; START splits the list across processes (multiclass on CPU is about 1 image/s per process).
usage (from kirinuki/): .venv/bin/python -I train/teacher_blobs.py SOURCE LIST SRC OUT [LIMIT] [START]
e.g. train/teacher_blobs.py hagrid data/hagrid_v1/train_500.txt teacher_e8z4k teacher_e8z4kfp 9000
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from run import ORG, SOURCES, MulticlassPerson, SegmenterPerson  # noqa: E402

MIN_SHARE = 0.1


def drop_blobs(teacher, person):
    """teacher: HxW uint8 person probability. person: HxW bool, either model's person. Returns the teacher without the
    blobs too little of which is person."""
    n, label = cv2.connectedComponents((teacher >= 128).astype(np.uint8), connectivity=8)
    if n <= 2:
        return teacher
    shares = np.array([person[label == c].mean() for c in range(1, n)])
    drop = [c for c in range(1, n) if shares[c - 1] < MIN_SHARE and shares[c - 1] < shares.max()]
    out = teacher.copy()
    out[np.isin(label, drop)] = 0
    return out


def at(prob, size):
    """A 256x256 person probability at the teacher's size, saved and resized the way the teacher masks are (#251)."""
    return np.asarray(Image.fromarray((prob * 255).astype(np.uint8)).resize(size, Image.BILINEAR)) >= 128


def main():
    source, list_file, src, out = sys.argv[1:5]
    lines = (Path.cwd() / list_file).read_text().split()
    lines = lines[:int(sys.argv[5])] if len(sys.argv) > 5 else lines
    lines = lines[int(sys.argv[6]):] if len(sys.argv) > 6 else lines
    data = ORG / ".cache/train-data"
    (data / f"{source}_{out}").mkdir(exist_ok=True)
    for other in data.glob(f"*_{src}"):
        link = data / f"{other.name[:-len(src)]}{out}"
        if other.name != f"{source}_{src}" and not link.exists():
            link.symlink_to(other.name)
    seg, mc = SegmenterPerson(256).eval(), MulticlassPerson().eval()
    done = 0
    for i in range(0, len(lines), 32):
        chunk = [l for l in lines[i:i + 32] if not (data / f"{source}_{out}" / f"{Path(l).stem}.png").exists()]
        if not chunk:
            continue
        x = torch.stack([torch.from_numpy(np.array(Image.open(SOURCES[source](l)).convert("RGB").resize((256, 256), Image.BILINEAR)))
                         for l in chunk]).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.no_grad():
            ps, pm = torch.sigmoid(seg(x))[:, 0].numpy(), torch.sigmoid(mc(x))[:, 0].numpy()
        for l, s, m in zip(chunk, ps, pm):
            stem = Path(l).stem
            teacher = np.asarray(Image.open(data / f"{source}_{src}" / f"{stem}.png").convert("RGB").getchannel("R"))
            size = teacher.shape[::-1]
            Image.fromarray(drop_blobs(teacher, at(s, size) | at(m, size))).convert("RGB").save(data / f"{source}_{out}" / f"{stem}.png")
        done += len(chunk)
    print(f"{source} {out}: wrote {done} of {len(lines)}")


if __name__ == "__main__":
    main()
