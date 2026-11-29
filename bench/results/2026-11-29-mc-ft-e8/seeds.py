from pathlib import Path
import numpy as np, mediapipe as mp
from PIL import Image
from cutout import SIZE, to_640x480
from finger_core import landmarker, from_landmarks, cores, THRESHOLD, KEPT
C = Path("../.cache")
SETS = {"peace_300": {"base": C/"zft/base_gpu", "e8s0": C/"zft/e8_gpu", "e8s1": C/"zs1/peace", "e8s2": C/"zs2/peace", "soup3": C/"zsoup/peace", "e8s0zoom": C/"zs1z/e8zoom"},
        "palm_300": {"base": C/"zpalm/gpu", "e8s0": C/"zft/e8_palm", "e8s1": C/"zs1/palm", "e8s2": C/"zs2/palm", "soup3": C/"zsoup/palm", "e8s0zoom": C/"zs1z/e8zoom_palm"}}
det = landmarker()
for lst, M in SETS.items():
    rows = []
    for rel in Path(f"data/hagrid_v1/{lst}.txt").read_text().split():
        path = Path("data/hagrid_v1") / rel
        rgb = np.array(to_640x480(Image.open(path).convert("RGB")))
        hands = [from_landmarks(lm) for lm in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).hand_landmarks]
        m = {k: np.asarray(Image.open(d/f"{path.stem}.png").convert("L").resize(SIZE, Image.BILINEAR))/255.0 >= THRESHOLD for k, d in M.items()} if hands else {}
        for hand in hands:
            for _, _, _, core in cores(hand):
                if core.any():
                    rows.append((path.stem, *[m[k][core].mean() >= KEPT for k in M]))
    imgs = np.array([r[0] for r in rows]); K = np.array([r[1:] for r in rows], float)
    def se(d):
        u = np.unique(imgs)
        resid = np.array([d[imgs == i].sum() - d.mean() * (imgs == i).sum() for i in u])
        return np.sqrt(len(u) / (len(u) - 1) * (resid ** 2).sum()) / len(d)
    names = list(M)
    print(lst, "fingers", len(rows), " ".join(f"{k} {K[:,j].mean():.4f}" for j, k in enumerate(names)))
    for a, b in [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (2, 1), (3, 1), (4, 1), (5, 1)]:
        d = K[:, a] - K[:, b]
        print(f"  {names[a]}-{names[b]} {d.mean():+.4f} se {se(d):.4f} gained {(d>0).sum()} lost {(d<0).sum()}")
