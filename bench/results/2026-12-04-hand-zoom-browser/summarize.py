"""Median over repeats of the with-readback p50 and p95 per input and mode of a litert.html result JSON (#160).

usage: python3 -I bench/results/2026-12-04-hand-zoom-browser/summarize.py RESULT.json
The first repeat of each mode is dropped (#136). hands/frame is the mean number of hand squares that ran a second pass.
"""
import json
import statistics
import sys
from collections import defaultdict

result = json.load(open(sys.argv[1]))
if "error" in result:
    raise SystemExit(result["error"])
runs = defaultdict(list)
for r in result["results"]:
    runs[(r["input"], r["mode"])].append(r)
print("| input | mode | repeats | p50 ms | p95 ms (median) | p95 range | hands/frame |")
print("| --- | --- | --- | --- | --- | --- | --- |")
for (inp, mode), rs in runs.items():
    rs = rs[1:] or rs
    p50 = statistics.median(r["with_readback_ms"]["p50"] for r in rs)
    p95 = [r["with_readback_ms"]["p95"] for r in rs]
    hands = sum(r["hand_boxes"] for r in rs) / sum(r["frames"] for r in rs)
    name = mode.removeprefix("LITERT_WEBGPU_").removesuffix("_COMPOSITE")
    print(f"| {inp} | {name} | {len(rs)} | {p50:.1f} | {statistics.median(p95):.1f} | {min(p95)}–{max(p95)} | {hands:.2f} |")
