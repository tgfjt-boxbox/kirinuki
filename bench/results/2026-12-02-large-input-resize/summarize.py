"""p95 of the area-average resize against the one-tap resize, per input and path, from latency/r<round>.json (python3 summarize.py).

Each round is one page load with REPEAT 2, so every cell has 2 p95 values per round. The table shows the median and range over all of them,
and the median of the per-round differences (area − point, each round's mean of its 2 p95)."""
import json
import statistics
from pathlib import Path

PAIRS = {"1 pass": ("LITERT_WEBGPU_GPUPRE_COMPOSITE", "LITERT_WEBGPU_GPUPRE_POINT_COMPOSITE"),
         "zoom every frame": ("LITERT_WEBGPU_ZOOM_ALWAYS_COMPOSITE", "LITERT_WEBGPU_ZOOM_ALWAYS_POINT_COMPOSITE")}
runs = [json.loads(f.read_text()) for f in sorted((Path(__file__).parent / "latency").glob("r*.json"))]
assert all("error" not in r for r in runs)
print(f"rounds {len(runs)}, area_vs_point_max_abs_diff {runs[0]['area_vs_point_max_abs_diff']}")
print("input\tpath\tfield\tpoint p95 median (range)\tarea p95 median (range)\tarea − point per round, median (rounds)")
for inp in ("static", "static720", "static1080"):
    for path, (area, point) in PAIRS.items():
        for field in ("segment_ms", "with_readback_ms"):
            def p95s(r, mode):
                return [m[field]["p95"] for m in r["results"] if m["input"] == inp and m["mode"] == mode]
            a = [v for r in runs for v in p95s(r, area)]
            p = [v for r in runs for v in p95s(r, point)]
            d = [round(statistics.mean(p95s(r, area)) - statistics.mean(p95s(r, point)), 2) for r in runs]
            print(f"{inp}\t{path}\t{field}\t{statistics.median(p)} ({min(p)}–{max(p)})\t{statistics.median(a)} ({min(a)}–{max(a)})\t{statistics.median(d):+.2f} {d}")
