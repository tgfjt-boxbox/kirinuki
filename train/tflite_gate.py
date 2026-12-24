"""Put three selfie_segmenter-shaped tflites into one graph that keeps fingers near hands and the original's care elsewhere (#367).

usage: .venv/bin/python -I train/tflite_gate.py BASE.tflite STUDENT.tflite GATE.tflite OUT.tflite [--mean-bias B] [--reach CELLS]

away = sigmoid((BASE's logit + STUDENT's logit) / 2 + B), and OUT = away + near * (STUDENT - away). Two nets that fail in different
places average to fewer background pixels at the same share of missed person than either alone.
The gate is a model trained on hand boxes. Its output is averaged to a 48 x 48 grid and each cell takes the largest value
within CELLS cells (default 6, an eighth of the frame), so `near` is close to 1 on a hand and the forearm next to it.
OUT takes and returns the student's size; the base and the gate can have their own, and the graph resizes for them. It keeps
the student's metadata and labels, so MediaPipe's ImageSegmenter loads it in selfie_segmenter's place and runs it as one inference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tflite

sys.path.insert(0, str(Path(__file__).parent))
from tflite_export import serialize  # noqa: E402
from tflite_torch import TFLiteModule  # noqa: E402

GRID = 48
OP, OPT = tflite.BuiltinOperator, tflite.BuiltinOptions


def options(table, **fields):
    """A function that writes the options table with these fields to a flatbuffer builder."""
    mod = sys.modules[getattr(tflite, table).__module__]

    def write(b):
        mod.Start(b)
        for k, v in fields.items():
            getattr(mod, "Add" + k)(b, v)
        return mod.End(b)
    return write


class Graph:
    """Tensors, buffers, operators and operator codes of one tflite under construction, in the form serialize takes."""

    def __init__(self):
        self.buffers, self.tensors, self.ops, self.codes = [], [], [], []

    def tensor(self, name, shape, kind=tflite.TensorType.FLOAT32, data=b""):
        self.buffers.append(data)
        self.tensors.append({"name": name.encode(), "shape": tuple(shape), "sig": None, "type": kind, "buffer": len(self.buffers) - 1})
        return len(self.tensors) - 1

    def op(self, name, ins, shape, table, version=1, **fields):
        code = getattr(OP, name)
        if (code, code, version, None) not in self.codes:
            self.codes.append((code, code, version, None))
        out = self.tensor(f"mix/{name.lower()}{len(self.tensors)}", shape)
        write = options(table, **fields) if table != "NONE" else None
        self.ops.append((self.codes.index((code, code, version, None)), ins, [out], getattr(OPT, table), write, name))
        return out

    def resize(self, x, size):
        shape = self.tensors[x]["shape"]
        if shape[1] == size:
            return x
        to = self.tensor(f"mix/size{len(self.tensors)}", (2,), tflite.TensorType.INT32, np.array([size, size], np.int32).tobytes())
        return self.op("RESIZE_BILINEAR", [x, to], (1, size, size, shape[3]), "ResizeBilinearOptions", version=3, HalfPixelCenters=True)

    def pool(self, name, x, k, stride, padding):
        _, h, _, c = self.tensors[x]["shape"]
        return self.op(name, [x], (1, h // stride, h // stride, c), "Pool2DOptions", Padding=padding, StrideW=stride, StrideH=stride,
                       FilterWidth=k, FilterHeight=k)

    def scalar(self, value):
        return self.tensor(f"mix/scalar{len(self.tensors)}", (1,), data=np.float32(value).tobytes())

    def logit(self, probability):
        """the input of the LOGISTIC that makes this output"""
        name, ins = next((o[5], o[1]) for o in self.ops if o[2] == [probability])
        assert name == "LOGISTIC", f"the model ends in {name}, not in a person probability"
        return ins[0]

    def mix(self, name, a, b):
        return self.op(name, [a, b], self.tensors[a]["shape"], f"{name.capitalize()}Options")

    def include(self, path, prefix, x=None):
        """Append the graph at path, reading tensor x (its own input if None). Returns its output."""
        m = tflite.Model.GetRootAsModel(path.read_bytes(), 0)
        g, net = m.Subgraphs(0), TFLiteModule(path)
        assert x is None or tuple(g.Tensors(net.inputs[0]).ShapeAsNumpy()) == self.tensors[x]["shape"], f"{path} takes another size"
        nt, nb, nc = len(self.tensors), len(self.buffers), len(self.codes)
        at = lambda i: x if x is not None and i == net.inputs[0] else int(i) + nt if i >= 0 else -1
        for j in range(m.BuffersLength()):
            raw = m.Buffers(j).DataAsNumpy()
            self.buffers.append(raw.tobytes() if isinstance(raw, np.ndarray) else b"")
        for t in (g.Tensors(i) for i in range(g.TensorsLength())):
            self.tensors.append({"name": prefix.encode() + t.Name(), "shape": tuple(t.ShapeAsNumpy()), "sig": None, "type": t.Type(),
                                 "buffer": t.Buffer() + nb})
        for c in (m.OperatorCodes(j) for j in range(m.OperatorCodesLength())):
            self.codes.append((c.DeprecatedBuiltinCode(), c.BuiltinCode(), c.Version(), c.CustomCode()))
        for op, (name, ins, outs, opts) in zip((g.Operators(k) for k in range(g.OperatorsLength())), net.ops):
            self.ops.append((op.OpcodeIndex() + nc, [at(i) for i in ins], [at(i) for i in outs], op.BuiltinOptionsType(),
                             op.CustomOptionsAsNumpy().tobytes() if isinstance(opts, tuple) else opts, name))
        return at(net.outputs[0])


def size_of(path):
    g = tflite.Model.GetRootAsModel(path.read_bytes(), 0).Subgraphs(0)
    return int(g.Tensors(int(g.InputsAsNumpy()[0])).ShapeAsNumpy()[1])


def merge(base, student, gate, mean_bias, reach):
    model = tflite.Model.GetRootAsModel(student.read_bytes(), 0)
    sub, size = model.Subgraphs(0), size_of(student)
    g = Graph()
    # serialize copies the student's metadata with its buffer numbers, so the student's buffers stay first
    ps = g.include(student, "student/")
    x = int(sub.InputsAsNumpy()[0])
    base_logit = g.logit(g.include(base, "base/", g.resize(x, size_of(base))))
    g.ops.pop()  # the base's own LOGISTIC, which nothing reads
    total = g.mix("ADD", g.resize(base_logit, size), g.logit(ps))
    mean = g.mix("ADD", g.mix("MUL", total, g.scalar(.5)), g.scalar(mean_bias))
    away = g.op("LOGISTIC", [mean], g.tensors[mean]["shape"], "NONE")
    near = g.include(gate, "gate/", g.resize(x, size_of(gate)))
    cell = size_of(gate) // GRID
    if reach:
        near = g.pool("AVERAGE_POOL_2D", near, cell, cell, tflite.Padding.VALID)
        near = g.pool("MAX_POOL_2D", near, 2 * reach + 1, 1, tflite.Padding.SAME)
    near = g.resize(near, size)
    y = g.mix("ADD", away, g.mix("MUL", near, g.mix("SUB", ps, away)))
    g.tensors[x]["name"] = sub.Tensors(x).Name()
    g.tensors[y]["name"] = sub.Tensors(int(sub.OutputsAsNumpy()[0])).Name()
    return serialize(model, student, g.buffers, g.tensors, g.ops, g.codes, [x], [y])


def main():
    ap = argparse.ArgumentParser()
    for name in ("base", "student", "gate", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--mean-bias", type=float, default=0.0)
    ap.add_argument("--reach", type=int, default=6)
    a = ap.parse_args()
    a.out.write_bytes(merge(a.base, a.student, a.gate, a.mean_bias, a.reach))
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
