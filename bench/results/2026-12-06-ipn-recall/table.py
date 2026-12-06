"""Hand and edge recall of each configuration against base, from bench/hand_flicker.py --video --truth JSON (#190)."""
import json
import sys
from pathlib import Path

NAMES = ("6f", "6f_every3", "6f_every3_lag1", "s3fm")

print("Recall is the share of IPN Hand's hand mask that the person mask covers, averaged over clips; ± is the SE of the")
print("paired difference over clips, and better/worse count the clips where the configuration covers more/less.\n")
print("| run | clips | base hand | base edge | config | hand − base | edge − base | better / worse (edge) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for path in sys.argv[1:]:
    s = json.loads(Path(path).read_text())["summary"]
    for name in NAMES:
        h, e = s[name]["hand_recall_minus_base"], s[name]["edge_recall_minus_base"]
        print(f"| {Path(path).stem} | {s['clips_with_hand']} | {s['base']['hand_recall']:.4f} | "
              f"{s['base']['edge_recall']:.4f} | {name} | {h['mean']:+.4f} ± {h['se']:.4f} | "
              f"{e['mean']:+.4f} ± {e['se']:.4f} | {e['worse_clips']} / {e['better_clips']} |")
