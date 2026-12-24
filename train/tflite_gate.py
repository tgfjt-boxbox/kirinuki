"""Put three selfie_segmenter-shaped tflites into one graph that keeps fingers near hands and the original's care elsewhere (#367).

usage: .venv/bin/python -I train/tflite_gate.py BASE.tflite STUDENT.tflite GATE.tflite OUT.tflite [--mean-bias B] [--reach CELLS]
           [--prev STUDENT.prev.json --history H] [--branch GATE.branch.json]

away = sigmoid((BASE's logit + STUDENT's logit) / 2 + B), and OUT = away + near * (STUDENT - away). Two nets that fail in different
places average to fewer background pixels at the same share of missed person than either alone.
The gate is a model trained on hand boxes. Its output is averaged to a 48 x 48 grid and each cell takes the largest value
within CELLS cells (default 6, an eighth of the frame), so `near` is close to 1 on a hand and the forearm next to it.
OUT takes and returns the student's size; the base and the gate can have their own, and the graph resizes for them. It keeps
the student's metadata and labels, so MediaPipe's ImageSegmenter loads it in selfie_segmenter's place and runs it as one inference.

--prev is for a --prev-mask student (#370): OUT then takes a 4th input channel, OUT's own last output in [0, 1], and the student's
`prev` conv becomes part of the graph. H x (2 x last output - 1) is added to the logits of STUDENT and of away, which holds back the
flicker of the base, a net that sees one frame at a time. A last output of all zeros, as before the first frame, adds nothing.

--branch is for a gate trained with --hand-branch on STUDENT's run (#372): it reads STUDENT's activations at 1/8 of the input, so only its
own coarse layers join the graph.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tflite

sys.path.insert(0, str(Path(__file__).parent))
from run import HandBranch  # noqa: E402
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

    def op(self, name, ins, shape, table, version=1, out=None, **fields):
        code = getattr(OP, name)
        if (code, code, version, None) not in self.codes:
            self.codes.append((code, code, version, None))
        if out is None:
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

    def conv(self, x, weight, bias, out=None):
        """x through a convolution with this weight (out, height, width, in)"""
        weight, bias = np.float32(weight), np.float32(bias)
        ins = [x, self.tensor(f"mix/weight{len(self.tensors)}", weight.shape, data=weight.tobytes()),
               self.tensor(f"mix/bias{len(self.tensors)}", bias.shape, data=bias.tobytes())]
        return self.op("CONV_2D", ins, (*self.tensors[x]["shape"][:3], len(bias)), "Conv2DOptions", out=out, Padding=tflite.Padding.SAME,
                       StrideW=1, StrideH=1, DilationWFactor=1, DilationHFactor=1)

    def scalar(self, value):
        return self.tensor(f"mix/scalar{len(self.tensors)}", (1,), data=np.float32(value).tobytes())

    def sigmoid(self, x):
        return self.op("LOGISTIC", [x], self.tensors[x]["shape"], "NONE")

    def logit(self, probability):
        """the input of the LOGISTIC that makes this output"""
        name, ins = next((o[5], o[1]) for o in self.ops if o[2] == [probability])
        assert name == "LOGISTIC", f"the model ends in {name}, not in a person probability"
        return ins[0]

    def mix(self, name, a, b):
        return self.op(name, [a, b], self.tensors[a]["shape"], f"{name.capitalize()}Options")

    def include_part(self, path, prefix, first, last, x):
        """Append the operators at path that lead from its tensor first, which x replaces, to its tensor last. Returns last."""
        whole = Graph()
        whole.include(path, prefix)
        at = [o[2][0] for o in whole.ops]
        ops = whole.ops[at.index(first) + 1:at.index(last) + 1]
        new = {first: x, -1: -1}
        for t in sorted({t for o in ops for t in o[1] + o[2]} - new.keys()):
            self.buffers.append(whole.buffers[whole.tensors[t]["buffer"]])
            self.tensors.append(dict(whole.tensors[t], buffer=len(self.buffers) - 1))
            new[t] = len(self.tensors) - 1
        nc = len(self.codes)
        self.codes += whole.codes
        self.ops += [(o[0] + nc, [new[t] for t in o[1]], [new[t] for t in o[2]], *o[3:]) for o in ops]
        return new[last]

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


def input_shape(path):
    g = tflite.Model.GetRootAsModel(path.read_bytes(), 0).Subgraphs(0)
    return [int(n) for n in g.Tensors(int(g.InputsAsNumpy()[0])).ShapeAsNumpy()]


def size_of(path):
    return input_shape(path)[1]


def student_input(prev):
    """(weight, bias) of the convolution from RGB and the last output to the student's RGB: RGB plus the run's `prev` conv,
    halved because the run added it to RGB in [-1, 1] and the graph takes [0, 1]"""
    conv = json.loads(prev.read_text())
    weight = np.zeros((3, 3, 3, 4), np.float32)
    weight[range(3), 1, 1, range(3)] = 1
    weight[..., 3] = np.float32(conv["weight"]).reshape(3, 3, 3) / 2
    return weight, np.float32(conv["bias"]) / 2


def merge(base, student, gate, mean_bias, reach, prev=None, history=0.0, branch=None):
    model = tflite.Model.GetRootAsModel(student.read_bytes(), 0)
    sub, size = model.Subgraphs(0), size_of(student)
    g = Graph()
    # serialize copies the student's metadata with its buffer numbers, so the student's buffers stay first
    ps = g.include(student, "student/")
    x = rgb = int(sub.InputsAsNumpy()[0])
    zs = g.logit(ps)
    if prev:
        x, x_student = g.tensor("rgb_and_last_output", (1, size, size, 4)), x
        ops, g.ops = g.ops[:-1], []  # the student's own LOGISTIC comes back below, after the history
        g.conv(x, *student_input(prev), out=x_student)
        g.ops += ops
        rgb = g.conv(x, np.eye(3, 4)[:, None, None], np.zeros(3))
    zb = g.logit(g.include(base, "base/", g.resize(rgb, size_of(base))))
    g.ops.pop()  # the base's own LOGISTIC, which nothing reads
    mean = g.mix("ADD", g.mix("MUL", g.mix("ADD", g.resize(zb, size), zs), g.scalar(.5)), g.scalar(mean_bias))
    if prev:
        pull = g.conv(x, [[[[0, 0, 0, 2 * history]]]], [-history])
        started = g.conv(x, [[[[0, 0, 0, 1]]]], [0])
        while g.tensors[started]["shape"][1] > 1:
            k = min(8, g.tensors[started]["shape"][1])
            started = g.pool("MAX_POOL_2D", started, k, k, tflite.Padding.VALID)
        pull = g.mix("MUL", pull, started)
        mean, ps = g.mix("ADD", mean, pull), g.sigmoid(g.mix("ADD", zs, pull))
    away = g.sigmoid(mean)
    if branch:
        assert size_of(gate) == size == 8 * GRID, "a branch gives one cell for 8 pixels of the student's input"
        last = json.loads(branch.read_text())
        near = g.include_part(gate, "gate/", HandBranch.SHARED, HandBranch.LAST, HandBranch.SHARED)
        near = g.sigmoid(g.conv(near, np.reshape(last["weight"], (1, 1, 1, -1)), last["bias"]))
        cell = 1
    else:
        near = g.include(gate, "gate/", g.resize(rgb, size_of(gate)))
        cell = size_of(gate) // GRID
    if reach:
        near = near if cell == 1 else g.pool("AVERAGE_POOL_2D", near, cell, cell, tflite.Padding.VALID)
        near = g.pool("MAX_POOL_2D", near, 2 * reach + 1, 1, tflite.Padding.SAME)
    near = g.resize(near, size)
    y = g.mix("ADD", away, g.mix("MUL", near, g.mix("SUB", ps, away)))
    if not prev:
        g.tensors[x]["name"] = sub.Tensors(x).Name()
    g.tensors[y]["name"] = sub.Tensors(int(sub.OutputsAsNumpy()[0])).Name()
    return serialize(model, student, g.buffers, g.tensors, g.ops, g.codes, [x], [y])


def main():
    ap = argparse.ArgumentParser()
    for name in ("base", "student", "gate", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--mean-bias", type=float, default=0.0)
    ap.add_argument("--reach", type=int, default=6)
    ap.add_argument("--prev", type=Path)
    ap.add_argument("--history", type=float, default=0.0)
    ap.add_argument("--branch", type=Path)
    a = ap.parse_args()
    a.out.write_bytes(merge(a.base, a.student, a.gate, a.mean_bias, a.reach, a.prev, a.history, a.branch))
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
