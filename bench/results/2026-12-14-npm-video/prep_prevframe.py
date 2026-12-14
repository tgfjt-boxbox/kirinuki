"""usage (from kirinuki/): prep_prevframe.py SHARD NSHARDS -> .cache/train-data/ipn_prevframes/<stem>.jpg, frame t-k for each
pair of ipn_ids.txt (#292). k is drawn as in prep_ipn.py; it need not match ipn_prev_hv, which #292 does not read."""
import csv, random, sys
from pathlib import Path
import cv2
sys.path.insert(0, "train")
from run import ORG
shard, nshards = int(sys.argv[1]), int(sys.argv[2])
ipn, out = ORG / ".cache/z192/ipn", ORG / ".cache/train-data/ipn_prevframes"
out.mkdir(exist_ok=True)
want = set(Path(__file__).with_name("ipn_ids.txt").read_text().split())
meta = list(csv.DictReader(open(ORG / ".cache/z188/ipn/metadata.csv")))
done = 0
for v in sorted(m["Video Name"] for m in meta if m["Set"] == "train")[shard::nshards]:
    cap = cv2.VideoCapture(str(ipn / "videos" / f"{v}.avi"))
    rng = random.Random(v)
    for t in sorted(rng.sample(range(3, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1), 20)):
        k, stem = rng.randint(1, 3), f"{v.replace('#', '')}_{t:06d}"
        if stem not in want or (out / f"{stem}.jpg").exists():
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, t - k)
        ok, bgr = cap.read()
        if ok:
            cv2.imwrite(str(out / f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]); done += 1
print(f"shard {shard} frames {done}")
