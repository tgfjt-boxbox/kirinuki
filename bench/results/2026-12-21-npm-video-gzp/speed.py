"""usage: python3 speed.py RAW_DIR > speed_runs.tsv

RAW_DIR の rN_CONFIG.json（npm_seq.html の結果）ごとに、最初の 20 回を除いた segment() の p50 と p95 を出し、
最後に CONFIG ごとの中央値と範囲を標準エラーに出す。
"""
import json
import re
import statistics
import sys
from pathlib import Path

rows = {}
print("run\tconfig\tbackend\tvideo\tframes\tmasks\terrors\tp50_ms\tp95_ms")
for f in sorted(Path(sys.argv[1]).glob("r*_*.json")):
    run, config = re.fullmatch(r"(r\d+)_(.+)\.json", f.name).groups()
    d = json.loads(f.read_text())
    ms = sorted(d["ms"][20:])
    p50, p95 = ms[len(ms) // 2], ms[int(0.95 * len(ms))]
    rows.setdefault(config, []).append((p50, p95))
    print(f"{run}\t{config}\t{d['backend']}\t{d['previous']}\t{d['frames']}\t{d['images']}\t{len(d['errors'])}\t{p50:.1f}\t{p95:.1f}")
for config, v in sorted(rows.items()):
    p50, p95 = zip(*v)
    print(f"{config}: n={len(v)} p50 {statistics.median(p50):.1f} [{min(p50):.1f}, {max(p50):.1f}] p95 {statistics.median(p95):.1f} [{min(p95):.1f}, {max(p95):.1f}] ms", file=sys.stderr)
