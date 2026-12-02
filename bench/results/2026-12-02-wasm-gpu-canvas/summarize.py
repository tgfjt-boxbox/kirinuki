"""Median and range over the 3 alternating page loads per model, and the ratio to multiclass (LITERT_WASM_COMPOSITE, static)."""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
MODELS = ["selfie_multiclass_256x256", "selfie_segmenter", "sg_ft_e8_cos1e3_hard_s0"]

rows = {}
for m in MODELS:
    runs = [json.loads(p.read_text()) for p in sorted(HERE.glob(f"r*_{m}.json"))]
    assert len(runs) == 3, f"{m}: {len(runs)} runs"
    for r in runs:
        assert "error" not in r and not r["cpu_canvas"], m
        assert r["wasm_threads"] == 1 and r["wasm_runtime_threads"] == 1, "one thread"
    rows[m] = {
        "p50": [r["results"][0]["with_readback_ms"]["p50"] for r in runs],
        "p95": [r["results"][0]["with_readback_ms"]["p95"] for r in runs],
        "iou": min(r["wasm_mask_agreement_vs_mediapipe"]["person_iou"] for r in runs),
    }
base = statistics.median(rows[MODELS[0]]["p95"])
print("model\tp50 median\tp95 median [min, max]\tp95 / multiclass\tmin person_iou vs MediaPipe")
for m, r in rows.items():
    p95 = statistics.median(r["p95"])
    print(f"{m}\t{statistics.median(r['p50']):.1f}\t{p95:.1f} [{min(r['p95'])}, {max(r['p95'])}]\t{p95 / base:.3f}\t{r['iou']}")
