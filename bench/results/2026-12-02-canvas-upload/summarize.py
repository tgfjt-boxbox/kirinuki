"""p95 with the frame canvas on the CPU (willReadFrequently) against the GPU, per model, input and path (python3 summarize.py).

latency/<model>_r<round>_<cpu|gpu>.json: page loads alternate cpu, gpu, cpu, ... with REPEAT 2. small_ema_<cpu|gpu>.json: the EMA zoom boxes
on the moving small input, compared frame by frame to show that every frame's drawing reaches the model on both canvases."""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).parent / "latency"
runs = {}
for f in sorted(HERE.glob("*_r*_*.json")):
    model, _, canvas = f.stem.split("_")
    r = json.loads(f.read_text())
    assert "error" not in r and r["cpu_canvas"] == (canvas == "cpu"), f
    runs.setdefault((model, canvas), []).append(r)
print("model\tinput\tmode\tfield\tcpu canvas p95 median (range, n)\tgpu canvas p95 median (range, n)")
for model in ("student", "multiclass"):
    modes = sorted({m["mode"] for r in runs[model, "cpu"] for m in r["results"]})
    for inp in ("static", "static1080"):
        for mode in modes:
            for field in ("segment_ms", "with_readback_ms"):
                cells = []
                for canvas in ("cpu", "gpu"):
                    v = [m[field]["p95"] for r in runs[model, canvas] for m in r["results"] if m["input"] == inp and m["mode"] == mode]
                    cells.append(f"{round(statistics.median(v), 2)} ({min(v)}–{max(v)}, {len(v)})")
                print(f"{model}\t{inp}\t{mode.removeprefix('LITERT_WEBGPU_').removesuffix('_COMPOSITE')}\t{field}\t" + "\t".join(cells))
cpu, gpu = (json.loads((HERE / f"small_ema_{c}.json").read_text())["ema_boxes"]["small"] for c in ("cpu", "gpu"))
diffs = [max(abs(a - b) for a, b in zip(x["raw"], y["raw"])) for x, y in zip(cpu, gpu)]
moves = [max(abs(a - b) for a, b in zip(x["raw"], y["raw"])) for x, y in zip(cpu, cpu[1:])]
print(f"small EMA raw boxes, {len(diffs)} frames: cpu vs gpu canvas max coordinate gap median {statistics.median(diffs):.4f} "
      f"max {max(diffs):.4f}; frame-to-frame movement on the cpu canvas median {statistics.median(moves):.4f}")
