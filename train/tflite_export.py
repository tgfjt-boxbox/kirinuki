"""Write a fine-tuned `--init multiclass` or `--init selfie_segmenter` run back into its MediaPipe tflite so LiteRT.js
and MediaPipe load it.

usage: .venv/bin/python -I train/tflite_export.py RUN_DIR OUT.tflite [IMAGE...]
A --prev-mask run also writes OUT.prev.json, its `prev` conv in the form of npm/kirinuki-video.json.
With images, MediaPipe runs OUT.tflite on each and its confidence masks are compared with the PyTorch run.
Every trainable weight is a float32 or float16 tensor of the original graph (train/tflite_torch.py keys them by tensor
index), so the export overwrites each tensor's buffer bytes in place, in the tensor's own type, and leaves the graph,
shapes, and quantization alone.
"""
import json
import sys
from pathlib import Path

import tflite
import torch

sys.path.insert(0, str(Path(__file__).parent))
from run import TFLITE  # noqa: E402
from tflite_torch import TFLiteModule, compare  # noqa: E402

PREFIX = "net.params."
DTYPE = {tflite.TensorType.FLOAT32: "<f4", tflite.TensorType.FLOAT16: "<f2"}


def export(state, source):
    buf = bytearray(source.read_bytes())
    g = tflite.Model.GetRootAsModel(buf, 0)
    sub = g.Subgraphs(0)
    seen = set()
    for key, value in state.items():
        assert key.startswith(PREFIX), f"not a tflite weight: {key}"
        t = sub.Tensors(int(key[len(PREFIX):]))
        assert t.Type() in DTYPE and t.Buffer() not in seen, f"tensor {key} is not a float buffer of its own"
        seen.add(t.Buffer())
        b = g.Buffers(t.Buffer())
        field = b._tab.Offset(4)
        start, length = b._tab.Vector(field), b._tab.VectorLen(field)
        data = value.detach().cpu().numpy().astype(DTYPE[t.Type()])
        assert tuple(data.shape) == tuple(t.ShapeAsNumpy()) and data.nbytes == length, f"shape mismatch at {key}"
        buf[start:start + length] = data.tobytes()
    return bytes(buf), len(seen)


def check(state, source, out, images):
    net = TFLiteModule(source).eval()
    net.params.load_state_dict({k[len(PREFIX):]: v for k, v in state.items()})
    worst, agree = 0.0, []
    for _, diff, a in compare(net, out, images):
        worst = max(worst, float(diff.max()))
        agree.append(a)
    print(f"{len(images)} images: max |torch - mediapipe| {worst:.2e}, agreement min {min(agree):.4f}")


def main():
    run, out, images = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    state = torch.load(run / "student.pt", map_location="cpu")
    if "prev.weight" in state:
        prev = {"weight": state.pop("prev.weight").flatten().tolist(), "bias": state.pop("prev.bias").tolist()}
        out.with_suffix(".prev.json").write_text(json.dumps(prev) + "\n")
    source = TFLITE[json.loads((run / "history.json").read_text())["args"]["init"]]
    data, n = export(state, source)
    out.write_bytes(data)
    print(f"wrote {out} with {n} tensors from {run}")
    if images:
        check(state, source, out, images)


if __name__ == "__main__":
    main()
