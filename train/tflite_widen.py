"""Widen a selfie_segmenter-shaped TFLite model: every channel count C (except the 3 input and 1 output channels) becomes
round(C * K), and the widened model computes the same function as the input model (Net2Net).

Channel j of a widened space copies channel j mod C. A layer that reads a widened space splits each input weight among
the copies of its channel with random shares that sum to one, so the output is unchanged and the copies learn apart.
Every space with the same C uses the same copy map, so ADD and MUL of two spaces stay aligned.

The new weights go between the flatbuffer and the zip of associated files that MediaPipe appends, and the zip's
absolute offsets move with it. The old weight bytes stay in the file, unreferenced.

usage: .venv/bin/python -I train/tflite_widen.py IN.tflite OUT.tflite K [--seed N] [--check]
--check runs both models in PyTorch (train/tflite_torch.py) on random inputs and prints the largest difference.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import tflite

OP = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith("_")}
KEEP = {1, 3}
TENSOR_SHAPE, TENSOR_SHAPE_SIGNATURE, BUFFER_DATA = 4, 18, 4
NP = {tflite.TensorType.FLOAT32: np.float32, tflite.TensorType.FLOAT16: np.float16}


def op_name(model, op):
    code = model.OperatorCodes(op.OpcodeIndex())
    name = OP[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
    return code.CustomCode().decode() if name == "CUSTOM" else name


def widen(buf, k, rng):
    model = tflite.Model.GetRootAsModel(buf, 0)
    g = model.Subgraphs(0)
    width = lambda c: c if c in KEEP else round(c * k)
    copy_of = lambda c: np.arange(width(c)) % c
    shares = {}

    def share(c, n):
        """Random weights over the copies of each of c channels, summing to one per channel, for n output rows."""
        idx = copy_of(c)
        s = rng.uniform(0.5, 1.5, size=(n, len(idx)))
        total = np.zeros((n, c))
        np.add.at(total.T, idx, s.T)
        return s / total[:, idx]

    # The weight tensor each layer reads, through a DEQUANTIZE for float16 weights; role: "oihw" (CONV_2D and the
    # transpose conv, OHWI), "channel" (depthwise, bias, elementwise constants: last axis).
    source = {}
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        if op_name(model, op) == "DEQUANTIZE":
            source[int(op.OutputsAsNumpy()[0])] = int(op.InputsAsNumpy()[0])
    roles = {}
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        name, ins = op_name(model, op), [int(x) for x in op.InputsAsNumpy()]
        if name == "DEQUANTIZE":
            continue
        for pos, t in enumerate(ins):
            w = source.get(t, t)
            if t < 0 or g.Tensors(w).Type() not in NP or not model.Buffers(g.Tensors(w).Buffer()).DataLength():
                continue
            if name == "DEPTHWISE_CONV_2D":
                opts = tflite.DepthwiseConv2DOptions()
                opts.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
                assert opts.DepthMultiplier() == 1, f"op {i}: depth multiplier {opts.DepthMultiplier()}"
            role = "oihw" if name in ("CONV_2D", "Convolution2DTransposeBias") and pos == 1 else "channel"
            assert roles.setdefault(w, role) == role, f"tensor {w} is read both as {roles[w]} and {role}"

    new_data, new_shapes = {}, {}
    for w, role in roles.items():
        t = g.Tensors(w)
        arr = np.frombuffer(model.Buffers(t.Buffer()).DataAsNumpy().tobytes(), NP[t.Type()]).reshape(t.ShapeAsNumpy())
        a = arr.astype(np.float64)
        if role == "oihw":
            o, _, _, c = a.shape
            a = a[copy_of(o)][..., copy_of(c)] * share(c, width(o))[:, None, None, :]
        elif a.ndim and a.shape[-1] not in KEEP:
            a = a[..., copy_of(a.shape[-1])]
        new_data[w] = a.astype(arr.dtype)
        new_shapes[w] = a.shape
    for out, w in source.items():
        if w in new_shapes:
            new_shapes[out] = new_shapes[w]
    for i in range(g.TensorsLength()):
        t = g.Tensors(i)
        if i in new_shapes or t.ShapeLength() != 4 or model.Buffers(t.Buffer()).DataLength():
            continue
        s = list(t.ShapeAsNumpy())
        new_shapes[i] = (*s[:3], width(s[3]))
    return model, g, new_data, new_shapes


def int32_vector(tab, slot):
    o = tab.Offset(slot)
    return [tab.Vector(o) + 4 * j for j in range(tab.VectorLen(o))] if o else []


def write(buf, model, g, new_data, new_shapes):
    out = bytearray(buf)
    for i, shape in new_shapes.items():
        t = g.Tensors(i)
        for slot in (TENSOR_SHAPE, TENSOR_SHAPE_SIGNATURE):
            dims = int32_vector(t._tab, slot)
            if dims:
                assert len(dims) == len(shape), f"tensor {i}: rank {len(dims)} != {len(shape)}"
                for pos, v in zip(dims, shape):
                    struct.pack_into("<i", out, pos, -1 if struct.unpack_from("<i", out, pos)[0] == -1 else int(v))
    zip_start = buf.find(b"PK\x03\x04")
    zip_start = len(buf) if zip_start < 0 else zip_start
    head, tail = out[:zip_start], bytes(out[zip_start:])
    for w, data in new_data.items():
        b = model.Buffers(g.Tensors(w).Buffer())
        field = b._tab.Pos + b._tab.Offset(BUFFER_DATA)
        while (len(head) + 4) % 16:
            head.append(0)
        vec = len(head)
        raw = data.tobytes()
        head += struct.pack("<I", len(raw)) + raw
        struct.pack_into("<I", head, field, vec - field)
    delta = len(head) - zip_start
    tail = bytearray(tail)
    if tail:
        eocd = tail.rfind(b"PK\x05\x06")
        entries, cd_off = struct.unpack_from("<H", tail, eocd + 10)[0], struct.unpack_from("<I", tail, eocd + 16)[0]
        struct.pack_into("<I", tail, eocd + 16, cd_off + delta)
        p = cd_off - zip_start
        for _ in range(entries):
            assert tail[p:p + 4] == b"PK\x01\x02", "central directory entry expected"
            struct.pack_into("<I", tail, p + 42, struct.unpack_from("<I", tail, p + 42)[0] + delta)
            n, m, c = struct.unpack_from("<HHH", tail, p + 28)
            p += 46 + n + m + c
    return bytes(head + tail)


def check(a_path, b_path):
    import torch

    sys.path.insert(0, str(Path(__file__).parent))
    from tflite_torch import TFLiteModule

    a, b = TFLiteModule(a_path).eval(), TFLiteModule(b_path).eval()
    x = torch.rand(2, 256, 256, 3)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    print(f"max |difference| over 2 random images: {(ya - yb).abs().max().item():.2e}; "
          f"parameters {sum(p.numel() for p in a.parameters())} -> {sum(p.numel() for p in b.parameters())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("k", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    buf = Path(args.src).read_bytes()
    out = write(buf, *widen(buf, args.k, np.random.default_rng(args.seed)))
    Path(args.dst).write_bytes(out)
    print(f"{args.src} ({len(buf)} bytes) -> {args.dst} ({len(out)} bytes), K={args.k}")
    if args.check:
        check(args.src, args.dst)


if __name__ == "__main__":
    main()
