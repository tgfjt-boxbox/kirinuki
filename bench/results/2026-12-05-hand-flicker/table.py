import json
import sys
from pathlib import Path

print("| clips | config | flicker | minus base | xor px | minus base (worse / better clips) |")
print("| --- | --- | --- | --- | --- | --- |")
for path in sys.argv[1:]:
    s = json.loads(Path(path).read_text())["summary"]
    for name in ("base", "6f", "6f_every3", "s3fm"):
        c = s[name]
        f = c.get("flicker_minus_base")
        x = c.get("xor_px_minus_base")
        fd = f"{f['mean']:+.5f} ± {f['se']:.5f}" if f else ""
        xd = f"{x['mean']:+.0f} ± {x['se']:.0f} ({x['worse_clips']} / {x['better_clips']})" if x else ""
        print(f"| {Path(path).stem} ({s['clips']}) | {name} | {c['flicker']:.5f} | {fd} | {c['xor_px']:.0f} | {xd} |")
