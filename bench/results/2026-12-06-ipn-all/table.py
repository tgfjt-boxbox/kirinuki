"""Recall and box-shift tables over all of IPN Hand, split by background and illumination (#192).

usage: table.py METADATA_CSV OUT_DIR
OUT_DIR holds the bench/hand_flicker.py --video --truth --lags 1,2 JSON of each part of throw.txt and point.txt.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

meta = {row["Video Name"]: {k: v.strip() for k, v in row.items()} for row in csv.DictReader(open(sys.argv[1]))}
out = Path(sys.argv[2])
runs = {name: [r for p in sorted(out.glob(f"{name}.part?.json")) for r in json.loads(p.read_text())["rows"]]
        for name in ("throw", "point")}


def paired(rows, a, b, key):
    rows = [r for r in rows if key in r[b]]
    d = np.array([r[a][key] - r[b][key] for r in rows])
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return len(d), d.mean(), se, int((d > 0).sum()), int((d < 0).sum())


def video(row):
    return Path(row["image"].rsplit(" ", 1)[0]).stem


print("Recall is the share of IPN Hand's hand mask that the person mask covers, averaged over clips; ± is the SE of the")
print("paired difference over clips, and better/worse count the clips where the configuration covers more/less.\n")
print("| run | videos | clips | base edge | config | hand − base | edge − base | better / worse (edge) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for name, rows in runs.items():
    hand = [r for r in rows if "edge_recall" in r["base"]]
    base_edge = np.mean([r["base"]["edge_recall"] for r in hand])
    for config in ("6f", "6f_every3", "6f_every3_lag1", "s3fm"):
        _, h, hse, _, _ = paired(hand, config, "base", "hand_recall")
        n, e, ese, better, worse = paired(hand, config, "base", "edge_recall")
        print(f"| {name} | {len({video(r) for r in hand})} | {n} | {base_edge:.4f} | {config} | {h:+.4f} ± {hse:.4f} | "
              f"{e:+.4f} ± {ese:.4f} | {better} / {worse} |")

print("\nEdge recall minus base, by the background and illumination of metadata.csv.\n")
print("| run | split | videos | clips | base edge | 6f_every3 − base | s3fm − base |")
print("| --- | --- | --- | --- | --- | --- | --- |")
for name, rows in runs.items():
    hand = [r for r in rows if "edge_recall" in r["base"]]
    for column in ("Background", "Illumination"):
        for value in sorted({meta[video(r)][column] for r in hand}):
            group = [r for r in hand if meta[video(r)][column] == value]
            cells = [paired(group, c, "base", "edge_recall") for c in ("6f_every3", "s3fm")]
            print(f"| {name} | {column} {value} | {len({video(r) for r in group})} | {len(group)} | "
                  f"{np.mean([r['base']['edge_recall'] for r in group]):.4f} | "
                  + " | ".join(f"{m:+.4f} ± {se:.4f}" for _, m, se, _, _ in cells) + " |")

print("\noff_6f and xor_px are pixels per scored frame; ± is the SE of the paired difference over clips.\n")
print("| run | lag | off_6f held − 6f_every3 | off_6f shift − 6f_every3 | off_6f shift − held | xor_px shift − held |")
print("| --- | --- | --- | --- | --- | --- |")
for name, rows in runs.items():
    for lag in (0, 1, 2):
        held = f"6f_every3_lag{lag}" if lag else "6f_every3"
        shift = f"{held}_shift"
        cells = [paired(rows, a, b, k) for a, b, k in ((held, "6f_every3", "off_6f"), (shift, "6f_every3", "off_6f"),
                                                       (shift, held, "off_6f"), (shift, held, "xor_px"))]
        print(f"| {name} ({len(rows)}) | {lag} | " + " | ".join(f"{m:+.0f} ± {se:.0f}" for _, m, se, _, _ in cells) + " |")
