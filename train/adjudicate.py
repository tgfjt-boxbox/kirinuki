"""Teacher `zs75`: `zr75` (train/teacher.py) with its far false positives removed by a third model (#363).
zr75 starts from selfie_segmenter, which takes desks, laptops and chairs beside a person as person. Where zr75 says person but
selfie_multiclass says background, more than 1.2% of the frame off multiclass's outline and outside each hand box grown 4x, each
region over 0.3% of the person goes to SAM 2.1 large, prompted with the undisputed person: under half covered by SAM's mask, it
takes multiclass's probability. Smaller regions keep zr75. All models are Apache-2.0.

usage (from kirinuki/): PYTHONPATH=<sam2 source> .venv/bin/python train/adjudicate.py IDS K N
labels shard K of N of IDS (commons_frames ids labelled by teacher.py) into .cache/train-data/commons_teacher_zs75/.
With --no-sam every disputed pixel takes multiclass's probability, without SAM 2.1: teacher `zc75`, in commons_teacher_zc75/.
The hand boxes stay zr75's: commons_teacher_<name>_box/ becomes a link to them, since train/run.py --box-weight reads a missing
folder as no hands. SAM 2.1's checkpoint is .cache/sam2/sam2.1_hiera_large.pt and its package needs torchvision. About 7 s per
disputed image on 2 CPU threads."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ORG, build  # noqa: E402

DATA = ORG / ".cache/train-data"
FRAMES, LABELS, BOXES = (DATA / f"commons_{d}" for d in ("frames", "teacher_zr75", "teacher_zr75_box"))


def multiclass_person(model, frame):
    """selfie_multiclass's person probability at 256 (uint8)"""
    x = torch.from_numpy(np.array(frame.resize((256, 256), Image.BILINEAR))).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.no_grad():
        return np.round(torch.sigmoid(model(x))[0, 0].numpy() * 255).astype(np.uint8)


def without_far(label, person256, boxes):
    """label lowered to multiclass's probability away from multiclass's person and from the hands"""
    h, w = label.shape
    far = cv2.resize(cv2.dilate((person256 >= 128).astype(np.uint8), np.ones((7, 7), np.uint8)), (w, h),
                     interpolation=cv2.INTER_NEAREST) == 0
    for x0, y0, bw, bh, _ in cv2.connectedComponentsWithStats((boxes >= 128).astype(np.uint8))[2][1:]:
        r = max(bw, bh) * 4 / 1.3 / 2  # the stored boxes are already grown 1.3x
        cx, cy = x0 + bw / 2, y0 + bh / 2
        far[max(0, int(cy - r)):int(cy + r), max(0, int(cx - r)):int(cx + r)] = False
    return np.where(far, np.minimum(label, cv2.resize(person256, (w, h), interpolation=cv2.INTER_LINEAR)), label).astype(np.uint8)


def disputed_regions(label, lowered, agreed_area):
    u = cv2.morphologyEx(((label > 127) & (lowered <= 127)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, regions, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(u, np.ones((5, 5), np.uint8)))
    return [regions == k for k in range(1, n) if stats[k, 4] >= .003 * agreed_area]


def inner_points(agreed):
    """the point deepest inside the person in each third of its height"""
    ys = np.nonzero(agreed)[0]
    depth = cv2.distanceTransform(np.pad(agreed, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    points = []
    for f0, f1 in ((0, .3), (.3, .6), (.6, 1.01)):
        d = depth.copy()
        d[:int(ys.min() + f0 * (np.ptp(ys) + 1))] = 0
        d[int(ys.min() + f1 * (np.ptp(ys) + 1)):] = 0
        if d.max() > 3:
            y, x = np.unravel_index(d.argmax(), d.shape)
            points.append((x, y))
    return np.array(points, np.float32)


def sam_person(predictor, frame, agreed):
    """SAM's mask of the person, or None when it misses over a fifth of the undisputed part"""
    ys, xs = np.nonzero(agreed)
    points = inner_points(agreed)
    with torch.inference_mode():
        predictor.set_image(np.asarray(frame))
        masks, _, _ = predictor.predict(point_coords=points, point_labels=np.ones(len(points)), multimask_output=False,
                                        box=np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32))
    mask = masks[0] > 0
    return mask if mask[agreed > 0].mean() >= .8 else None


def adjudicate(ident, multiclass, predictor=None):
    label, boxes = (np.asarray(Image.open(d / f"{ident}.png").convert("L")) for d in (LABELS, BOXES))
    frame = Image.open(FRAMES / f"{ident}.jpg").convert("RGB")
    lowered = without_far(label, multiclass_person(multiclass, frame), boxes)
    if predictor is None:
        return lowered
    agreed = ((label > 127) & (lowered > 127)).astype(np.uint8)
    regions = disputed_regions(label, lowered, max(agreed.sum(), 1))
    if not regions or agreed.sum() <= 1000:
        return label
    person = sam_person(predictor, frame, agreed)
    if person is None:
        return label
    for region in regions:
        if person[region].mean() < .5:
            label = np.where(region, lowered, label)
    return label


def sam_predictor():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(ORG / ".cache/sam2/sam2.1_hiera_large.pt"), device="cpu"))


def main():
    use_sam = "--no-sam" not in sys.argv
    path, k, n = (a for a in sys.argv[1:] if a != "--no-sam")
    torch.set_num_threads(2)
    multiclass = build({"init": "multiclass"}).eval()
    predictor = sam_predictor() if use_sam else None
    out = DATA / ("commons_teacher_zs75" if use_sam else "commons_teacher_zc75")
    out.mkdir(exist_ok=True)
    boxes = out.with_name(f"{out.name}_box")
    if not boxes.exists():
        boxes.symlink_to(BOXES.name)
    todo = [i for i in Path(path).read_text().split()[int(k)::int(n)] if not (out / f"{i}.png").exists()]
    for ident in todo:
        Image.fromarray(adjudicate(ident, multiclass, predictor).astype(np.uint8)).save(out / f"{ident}.png")
    print(f"shard {k}: {len(todo)} labelled")


if __name__ == "__main__":
    main()
