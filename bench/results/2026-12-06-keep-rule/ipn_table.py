"""Edge recall and flicker of the hand-zoom configurations over all of IPN Hand (#198).

usage: ipn_table.py OUT_DIR [CONFIG,...]
OUT_DIR holds the bench/hand_flicker.py --video --truth JSON of each part of throw.txt and point.txt.
"""
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
runs = {name: [r for p in sorted(out.glob(f"{name}.part?.json")) for r in json.loads(p.read_text())["rows"]]
        for name in ("throw", "point")}


def paired(rows, a, b, key):
    rows = [r for r in rows if key in r[b]]
    d = np.array([r[a][key] - r[b][key] for r in rows])
    return len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d)), int((d > 0).sum()), int((d < 0).sum())


print("Edge recall is the share of IPN Hand's hand mask within 3 px of its outline that the person mask covers, averaged")
print("over clips; xor_px is the pixels that change between consecutive masks. ± is the SE of the paired difference over")
print("clips, and more/less count the clips where the configuration's value is higher/lower.\n")
print("| run | clips | config | edge − base | more / less | edge − 6fm | more / less | xor_px − base | xor_px − 6fm |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for name, rows in runs.items():
    hand = [r for r in rows if "edge_recall" in r["base"]]
    for config in (sys.argv[2].split(",") if len(sys.argv) > 2 else ("6f_every3", "6fm", "6fc100")):
        n, e, ese, more, less = paired(hand, config, "base", "edge_recall")
        _, g, gse, gmore, gless = paired(hand, config, "6fm", "edge_recall")
        _, x, xse, _, _ = paired(rows, config, "base", "xor_px")
        _, y, yse, _, _ = paired(rows, config, "6fm", "xor_px")
        print(f"| {name} | {n} | {config} | {e:+.4f} ± {ese:.4f} | {more} / {less} | {g:+.4f} ± {gse:.4f} | "
              f"{gmore} / {gless} | {x:+.0f} ± {xse:.0f} | {y:+.1f} ± {yse:.1f} |")
