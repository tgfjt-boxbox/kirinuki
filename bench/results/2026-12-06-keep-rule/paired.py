"""Paired iou difference of every model in an eval_hand_gt.py JSON against one of them, with the SE over masks.

usage: python bench/results/2026-12-06-keep-rule/paired.py HAND_GT_JSON REF
"""
import json
import math
import sys

rows = json.load(open(sys.argv[1]))["per_mask"]
ref = sys.argv[2]
names = [k for k in rows[0] if k not in ("id", "list", ref)]
print(f"iou − {ref} over {len(rows)} masks (± SE of the paired difference)")
for n in names:
    d = [r[n]["iou"] - r[ref]["iou"] for r in rows]
    mean = sum(d) / len(d)
    se = math.sqrt(sum((v - mean) ** 2 for v in d) / (len(d) - 1) / len(d))
    print(f"{n:6} {mean:+.4f} ± {se:.4f}  higher {sum(v > 1e-9 for v in d)} lower {sum(v < -1e-9 for v in d)}")
