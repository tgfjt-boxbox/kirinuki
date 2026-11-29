"""Write a fine-tuned `--init multiclass` run back into the selfie_multiclass tflite so LiteRT.js and MediaPipe load it.

usage: .venv/bin/python -I train/tflite_export.py RUN_DIR OUT.tflite [IMAGE...]
With images, MediaPipe runs OUT.tflite on each and the class probabilities are compared with the PyTorch run.
Every trainable weight is a float32 tensor of the original graph (train/tflite_torch.py keys them by tensor index),
so the export overwrites each tensor's buffer bytes in place and leaves the graph, shapes, and quantization alone.
"""
import sys
from pathlib import Path

import numpy as np
import tflite
import torch

SOURCE = Path(__file__).resolve().parents[1] / "models/selfie_multiclass_256x256.tflite"
PREFIX = "net.params."


def export(state, source=SOURCE):
    buf = bytearray(source.read_bytes())
    g = tflite.Model.GetRootAsModel(buf, 0)
    sub = g.Subgraphs(0)
    seen = set()
    for key, value in state.items():
        assert key.startswith(PREFIX), f"not a multiclass weight: {key}"
        t = sub.Tensors(int(key[len(PREFIX):]))
        assert t.Type() == tflite.TensorType.FLOAT32 and t.Buffer() not in seen, f"tensor {key} is not a float32 buffer of its own"
        seen.add(t.Buffer())
        b = g.Buffers(t.Buffer())
        field = b._tab.Offset(4)
        start, length = b._tab.Vector(field), b._tab.VectorLen(field)
        data = value.detach().cpu().numpy().astype("<f4")
        assert tuple(data.shape) == tuple(t.ShapeAsNumpy()) and data.nbytes == length, f"shape mismatch at {key}"
        buf[start:start + length] = data.tobytes()
    return bytes(buf), len(seen)


def check(state, out, images):
    import mediapipe as mp
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).parent))
    from tflite_torch import TFLiteModule

    net = TFLiteModule(SOURCE).eval()
    net.params.load_state_dict({k[len(PREFIX):]: v for k, v in state.items()})
    seg = mp.tasks.vision.ImageSegmenter.create_from_options(mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(out)), output_confidence_masks=True))
    worst, agree = 0.0, []
    for p in images:
        rgb = np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR))
        ref = np.stack([np.squeeze(m.numpy_view(), -1) for m in seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).confidence_masks], -1)
        with torch.no_grad():
            got = torch.softmax(net(torch.from_numpy(rgb[None].astype(np.float32) / 127.5 - 1)), -1)[0].numpy()
        worst = max(worst, float(np.abs(got - ref).max()))
        agree.append((got.argmax(-1) == ref.argmax(-1)).mean())
    print(f"{len(images)} images: max |torch - mediapipe| {worst:.2e}, argmax agreement min {min(agree):.4f}")


def main():
    run, out, images = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    state = torch.load(run / "student.pt", map_location="cpu")
    data, n = export(state)
    out.write_bytes(data)
    print(f"wrote {out} with {n} tensors from {run}")
    if images:
        check(state, out, images)


if __name__ == "__main__":
    main()
