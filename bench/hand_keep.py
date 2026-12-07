"""Rules for which one-pass pixels the hand squares keep, applied to masks already written (#198).

usage (from kirinuki/): .venv/bin/python bench/hand_keep.py FIRST_DIR ZOOM_DIR OUT_DIR RULE[,RULE...]

FIRST_DIR holds the one-pass masks (K = 0) and ZOOM_DIR the 6f masks of bench/hand_zoom.py, as <stem>.png person
probabilities; `{list}` in the three dirs becomes peace_300 and palm_300 when FIRST_DIR contains it, and `{rule}` in
OUT_DIR becomes the rule. hand_zoom.py's m keeps max(zoom, first) inside the squares, and with the feather blend that
equals max(6f, first) pixel by pixel, so a rule needs only the two masks. A one-pass mask of another size is resized
bilinearly to the 6f mask as hand_zoom.py --first does (EasyPortrait on the browser's 256x256 mask).
  m      max(6f, first), as 6fm
  fT     max(6f, first) where first > T/100, else 6f: only confident one-pass pixels come back
  zS     max(6f, first) where 6f > S/100, else 6f: a square that is sure of background keeps it
  cA     max(6f, first), except the 8-connected pieces that only first puts in the person (at 0.5) with fewer
         than A pixels of the 640x480 frame, which keep 6f: slivers between fingers versus whole lost fingers
sticky (#200) is c100 over a clip with hysteresis, for hand_flicker.py: a piece under LO pixels is dropped and one of
HI or more kept; in between, a piece that overlaps the pixels dropped in the frame before is dropped again, one that
overlaps the pixels kept is kept, and any other is decided at 100. On one frame it equals c100.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

LISTS = ("peace_300", "palm_300")
LO, MID, HI = 50, 100, 200


def pieces(first, zoom):
    """Labels of the 8-connected pieces that only first puts in the person, their areas, and the 640x480 scale."""
    added = ((first >= 128) & (zoom < 128)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(added, connectivity=8)
    return labels, stats[:, cv2.CC_STAT_AREA], first.shape[1] / 640 * first.shape[0] / 480


def sticky(first, zoom, state):
    """The sticky rule on one frame of a clip; state carries the dropped and kept pixels to the next frame."""
    labels, area, scale = pieces(first, zoom)
    dropped, kept = state.get("dropped"), state.get("kept")
    drop = []
    for i in range(1, len(area)):
        a = area[i] / scale
        if a < LO or a >= HI or dropped is None:
            drop.append(a < MID)
            continue
        piece = labels == i
        was_dropped, was_kept = (piece & dropped).any(), (piece & kept).any()
        drop.append(was_dropped if was_dropped != was_kept else a < MID)
    gone = np.isin(labels, 1 + np.flatnonzero(drop))
    state["dropped"], state["kept"] = gone, (labels > 0) & ~gone
    return np.where(gone, zoom, np.maximum(zoom, first))


def apply(rule, first, zoom):
    if rule == "m":
        return np.maximum(zoom, first)
    t = int(rule[1:])
    if rule[0] == "f":
        return np.where(first > t * 255 // 100, np.maximum(zoom, first), zoom)
    if rule[0] == "z":
        return np.where(zoom > t * 255 // 100, np.maximum(zoom, first), zoom)
    if rule[0] == "c":
        labels, area, scale = pieces(first, zoom)
        small = np.flatnonzero(area < t * scale)
        small = small[small > 0]
        return np.where(np.isin(labels, small), zoom, np.maximum(zoom, first))
    raise SystemExit(f"unknown rule {rule}")


def main():
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    first_dir, zoom_dir, out_dir, rules = sys.argv[1:]
    lists = LISTS if "{list}" in first_dir else ("",)
    done = 0
    for name in lists:
        f_dir, z_dir = (Path(d.replace("{list}", name)) for d in (first_dir, zoom_dir))
        for path in sorted(f_dir.glob("*.png")):
            zoom = np.asarray(Image.open(z_dir / path.name).convert("L"))
            first = np.asarray(Image.open(path).convert("L").resize(zoom.shape[::-1], Image.BILINEAR))
            for rule in rules.split(","):
                d = Path(out_dir.replace("{list}", name).replace("{rule}", rule))
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(apply(rule, first, zoom)).save(d / path.name)
            done += 1
    print(f"wrote {done} frames for rules {rules}")


if __name__ == "__main__":
    main()
