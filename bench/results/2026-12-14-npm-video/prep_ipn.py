"""usage (from kirinuki/): prep_ipn.py PAIRS_PER_VIDEO SHARD NSHARDS
Pairs of frames (t-k, t), k in 1..3, from IPN Hand's official train set (#290). Writes, for stem <video>_<t>:
  .cache/train-data/ipn_frames/<stem>.jpg            frame t, 640x480
  .cache/train-data/ipn_teacher_hv/<stem>.png        teacher for frame t
  .cache/train-data/ipn_teacher_hv_box/<stem>.png    255 inside the hand boxes of frame t
  .cache/train-data/ipn_prev_hv/<stem>.png           teacher for frame t-k (the previous mask)
Teacher: selfie_segmenter at 256 everywhere, multiclass at 256 inside each HandLandmarker hand box grown 2.2x about its
centre (the teacher proxy of #288)."""
import csv, random, sys
from pathlib import Path
import cv2, mediapipe as mp, numpy as np, torch
from PIL import Image
sys.path.insert(0, "train"); sys.path.insert(0, "bench")
from run import SegmenterPerson, MulticlassPerson, ORG
from finger_core import landmarker

per, shard, nshards = (int(a) for a in sys.argv[1:4])
ipn = ORG / ".cache/z192/ipn"
meta = list(csv.DictReader(open(ORG / ".cache/z188/ipn/metadata.csv")))
videos = sorted(m["Video Name"] for m in meta if m["Set"] == "train")[shard::nshards]
td = ORG / ".cache/train-data"
dirs = {k: td / k for k in ("ipn_frames", "ipn_teacher_hv", "ipn_teacher_hv_box", "ipn_prev_hv")}
for d in dirs.values():
    d.mkdir(exist_ok=True)
torch.set_num_threads(2)
seg, mc, det = SegmenterPerson(256).eval(), MulticlassPerson().eval(), landmarker()


def teacher(rgb):
    h, w = rgb.shape[:2]
    x = torch.from_numpy(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.no_grad():
        s, m = (cv2.resize(torch.sigmoid(n(x))[0, 0].numpy(), (w, h), interpolation=cv2.INTER_LINEAR) for n in (seg, mc))
    box = np.zeros((h, w), bool)
    for lm in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).hand_landmarks:
        xs, ys = np.array([q.x for q in lm]) * w, np.array([q.y for q in lm]) * h
        cx, cy, r = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, 1.1 * max(xs.max() - xs.min(), ys.max() - ys.min())
        x0, x1, y0, y1 = (int(np.clip(v, 0, n)) for v, n in ((cx - r, w), (cx + r, w), (cy - r, h), (cy + r, h)))
        box[y0:y1, x0:x1] = True
    return (np.where(box, m, s) * 255).astype(np.uint8), box


def frame(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, bgr = cap.read()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None


done = 0
for v in videos:
    cap = cv2.VideoCapture(str(ipn / "videos" / f"{v}.avi"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rng = random.Random(v)
    for t in sorted(rng.sample(range(3, n - 1), per)):
        stem = f"{v.replace('#', '')}_{t:06d}"
        if (dirs["ipn_prev_hv"] / f"{stem}.png").exists():
            continue
        k = rng.randint(1, 3)
        cur, prev = frame(cap, t), frame(cap, t - k)
        if cur is None or prev is None:
            continue
        y, box = teacher(cur)
        yp, _ = teacher(prev)
        Image.fromarray(cur).save(dirs["ipn_frames"] / f"{stem}.jpg", quality=95)
        Image.fromarray(y).convert("RGB").save(dirs["ipn_teacher_hv"] / f"{stem}.png")
        Image.fromarray(box.astype(np.uint8) * 255).save(dirs["ipn_teacher_hv_box"] / f"{stem}.png")
        Image.fromarray(yp).save(dirs["ipn_prev_hv"] / f"{stem}.png")
        done += 1
print(f"shard {shard} videos {len(videos)} pairs {done}")
