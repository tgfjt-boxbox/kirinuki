"""p95 per mode, main against the branch, from latency/<model>r<round>_<side>.json (python3 summarize.py)."""
import json
import statistics
from pathlib import Path

rows = {}
for f in sorted((Path(__file__).parent / "latency").glob("*.json")):
    side = f.stem.rsplit("_", 1)[1]
    r = json.loads(f.read_text())
    for m in r["results"]:
        for field in ("segment_ms", "with_readback_ms"):
            rows.setdefault((r["model"], m["mode"], field, side), []).append(m[field]["p95"])
print("model\tmode\tfield\tmain p95 median (runs)\tbranch p95 median (runs)")
for model, mode, field in sorted({k[:3] for k in rows}):
    main, branch = rows[model, mode, field, "main"], rows[model, mode, field, "branch"]
    print(f"{model}\t{mode}\t{field}\t{statistics.median(main)} {main}\t{statistics.median(branch)} {branch}")
