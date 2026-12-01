import json
import statistics
import sys
from pathlib import Path
here = Path(__file__).parent
for name in ("latency_multiclass.json", "latency_sg_ft_e8_lr3e4_s0.json"):
    d = json.loads((here / name).read_text())
    print(f"{d['model']} ({d['model_kind']}), mask vs MediaPipe person IoU cpu {d['mask_agreement_vs_mediapipe']['person_iou']} gpu {d['gpu_mask_agreement_vs_mediapipe']['person_iou']}")
    modes = {}
    for r in d["results"]:
        modes.setdefault(r["mode"], []).append(r)
    for mode, rs in modes.items():
        med = lambda k, q: statistics.median(r[k][q] for r in rs)
        print(f"  {mode:42s} runs {len(rs)} segment p50 {med('segment_ms','p50'):.1f} p95 {med('segment_ms','p95'):.1f}  with_readback p50 {med('with_readback_ms','p50'):.1f} p95 {med('with_readback_ms','p95'):.1f} ms")
