"""List HaGRID v1 images for choosing seeds, epochs, and recipes, apart from both training and evaluation, and unzip them.

usage: python3 -I scripts/select_list.py CLASS... [--per-class N]
Writes data/hagrid_v1/select_<class>_<N>.txt per class: the first N names in sorted order that are in no list in
data/hagrid_v1 (evaluation, training, or another selection list). scripts/train_list.py leaves select_* lists out of
training, and the picks come after its first 500 per class, so train_500.txt stays the same.
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "hagrid_v1"
ZIP = ROOT / "hagrid-sample-30k-384p.zip"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("classes", nargs="+")
    p.add_argument("--per-class", type=int, default=300)
    args = p.parse_args()
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
        for c in dict.fromkeys(args.classes):
            out = ROOT / f"select_{c}_{args.per_class}.txt"
            used = {line for f in ROOT.glob("*_*.txt") if f != out for line in f.read_text().split()}
            in_class = [n for n in names if f"/train_val_{c}/" in n and n not in used]
            assert len(in_class) >= args.per_class, f"{c}: only {len(in_class)} images outside the other lists"
            picked = in_class[: args.per_class]
            for n in picked:
                if not (ROOT / n).exists():
                    z.extract(n, ROOT)
            out.write_text("".join(f"{n}\n" for n in picked))
            print(f"{c}: {len(picked)} images, {len(used)} images in other lists left out -> {out}")


if __name__ == "__main__":
    main()
