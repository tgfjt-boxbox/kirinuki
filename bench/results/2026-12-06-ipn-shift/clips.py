"""Writes the clip lists of bench/hand_flicker.py --video from IPN Hand's Annot_List.txt (#188).

usage: clips.py IPN_DIR FRAMES
IPN_DIR holds Annot_List.txt and the extracted videos/*.avi. One clip per annotated gesture of a video that is
present, FRAMES long and centred on the gesture: throw.txt takes the four throws (G03-G06), point.txt takes pointing
with one finger (B0A), in which the hand steers a pointer.
"""
import csv
import sys
from pathlib import Path

ipn, frames = Path(sys.argv[1]), int(sys.argv[2])
videos = {p.stem: p.relative_to(ipn) for p in ipn.glob("videos/*")}
lists = {"throw": {"G03", "G04", "G05", "G06"}, "point": {"B0A"}}
out = {name: [] for name in lists}
for row in csv.DictReader((ipn / "Annot_List.txt").open()):
    start, end = int(row["t_start"]), int(row["t_end"])
    if row["video"] not in videos or end - start + 1 < frames:
        continue
    for name, labels in lists.items():
        if row["label"] in labels:
            out[name].append(f"{videos[row['video']]} {(start + end + 1 - frames) // 2}")
for name, lines in out.items():
    (ipn / f"{name}.txt").write_text("\n".join(lines) + "\n")
    print(name, len(lines))
