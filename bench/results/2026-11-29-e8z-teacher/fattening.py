from pathlib import Path
import numpy as np
import mediapipe as mp
from PIL import Image
from cutout import SIZE, to_640x480
from finger_core import landmarker, from_landmarks, cores, THRESHOLD, KEPT
from eval_person_iou import dilate

C = Path("../.cache")
MODELS = {"base": C/"zsel/peace_selfie_multiclass_256x256", "e8": C/"zsel/peace_mc_ft_e8", "teacher": C/"zsel/peace_mc_ft_e8_zoom", "e8z_s0": C/"zsel/peace_mc_ft_e8z_s0"}
RADII = [1, 2, 3, 4, 6, 8]
ids = Path("data/hagrid_v1/select_peace_300.txt").read_text().split()
det = landmarker()
kept = {k: [] for k in list(MODELS) + [f"base_d{r}" for r in RADII]}
box_area = {k: [] for k in kept}
ring_area = {k: [] for k in kept}
for rel in ids:
    path = Path("data/hagrid_v1") / rel
    rgb = np.array(to_640x480(Image.open(path).convert("RGB")))
    hands = [from_landmarks(lm) for lm in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).hand_landmarks]
    if not hands:
        continue
    m = {k: np.asarray(Image.open(d/f"{path.stem}.png").convert("L").resize(SIZE, Image.BILINEAR))/255.0 >= THRESHOLD for k, d in MODELS.items()}
    for r in RADII:
        m[f"base_d{r}"] = dilate(m["base"], r)
    for hand in hands:
        pts = np.array([p for f in hand.fingers.values() for p in f])
        pad = 0.5 * hand.scale_px
        x0, y0 = np.maximum(0, pts.min(0) - pad).astype(int)
        x1, y1 = np.minimum([SIZE[0], SIZE[1]], pts.max(0) + pad).astype(int)
        union = np.zeros(SIZE[::-1], bool)
        for name, _, _, core in cores(hand):
            if not core.any():
                continue
            union |= core
            for k, mk in m.items():
                kept[k].append((mk[core]).mean() >= KEPT)
        ring = dilate(union, max(2, round(0.25 * hand.scale_px))) & ~dilate(union, max(1, round(0.12 * hand.scale_px)))
        for k, mk in m.items():
            box_area[k].append(mk[y0:y1, x0:x1].mean())
            ring_area[k].append(mk[ring].mean() if ring.any() else np.nan)
base_box = np.array(box_area["base"]); base_ring = np.array(ring_area["base"])
print("model\tfinger_kept\tn\tbox_person_frac\tdelta_vs_base\tring_person_frac\tdelta_vs_base")
for k in kept:
    b = np.array(box_area[k]); rg = np.array(ring_area[k])
    print(f"{k}\t{np.mean(kept[k]):.4f}\t{len(kept[k])}\t{b.mean():.4f}\t{(b-base_box).mean():+.4f}\t{np.nanmean(rg):.4f}\t{np.nanmean(rg-base_ring):+.4f}")
