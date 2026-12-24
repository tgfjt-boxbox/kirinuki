"""Average the weights of runs that share an --init (a model soup, #363). Same size and speed as one run.
usage (from kirinuki/): .venv/bin/python -I train/soup.py NAME RUN=WEIGHT... [init=WEIGHT]
writes .cache/train-out/NAME (student.pt, history.json) as train/run.py does, so tflite_export.py and predict.py take it.
`init` is the untrained --init itself, e.g. the original selfie_segmenter. Weights must sum to 1."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ORG, build  # noqa: E402

OUT = ORG / ".cache/train-out"
SHAPE = ("init", "size", "width", "widen", "prev_mask")


def main():
    name = sys.argv[1]
    parts = {k: float(w) for k, w in (p.split("=") for p in sys.argv[2:])}
    if abs(sum(parts.values()) - 1) > 1e-6:
        sys.exit(f"weights sum to {sum(parts.values())}, not 1")
    runs = [k for k in parts if k != "init"]
    args = {k: json.loads((OUT / k / "history.json").read_text())["args"] for k in runs}
    first = args[runs[0]]
    for k in runs:
        if any(args[k].get(s) != first.get(s) for s in SHAPE):
            sys.exit(f"{k} and {runs[0]} differ in {SHAPE}")
    states = {k: build(first).state_dict() if k == "init" else torch.load(OUT / k / "student.pt", map_location="cpu") for k in parts}
    mean = {key: sum(w * states[k][key].double() for k, w in parts.items()).to(v.dtype) for key, v in states[runs[0]].items()}
    (OUT / name).mkdir(exist_ok=True)
    torch.save(mean, OUT / name / "student.pt")
    (OUT / name / "history.json").write_text(json.dumps({"args": {**first, "name": name}, "soup": parts, "runs": args}))
    print(name, parts)


if __name__ == "__main__":
    main()
