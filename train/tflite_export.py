"""Write a fine-tuned `--init multiclass` or `--init selfie_segmenter` run back into its MediaPipe tflite so LiteRT.js
and MediaPipe load it.

usage: .venv/bin/python -I train/tflite_export.py RUN_DIR OUT.tflite [IMAGE...] [--logit-bias B]
--logit-bias adds B to the person logit, through the bias of selfie_segmenter's last convolution: below 0 the mask takes
less background as person and loses more fingers, at the same size and speed (#339).
A --prev-mask run also writes OUT.prev.json, its `prev` conv, for train/tflite_gate.py --prev.
A --hand-branch run is written as a selfie_segmenter tflite whose coarse layers are the branch's, plus OUT.branch.json, the
convolution that turns them into the hand logit (B is added there), for train/tflite_gate.py --branch.
With images, MediaPipe runs OUT.tflite on each and its confidence masks are compared with the PyTorch run.
Every trainable weight is a float32 or float16 tensor of the original graph (train/tflite_torch.py keys them by tensor
index), so the export overwrites each tensor's buffer bytes in place, in the tensor's own type, and leaves the graph,
shapes, and quantization alone. A --widen run changes shapes, so its graph is rebuilt instead: the same
operators, tensors, buffers and metadata, with each tensor's shape and data taken from the module. A --size run is
written at 256 either way; train/tflite_resize.py takes it to its size.
"""
import argparse
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path

import flatbuffers
import numpy as np
import tflite
import torch

sys.path.insert(0, str(Path(__file__).parent))
from run import TFLITE  # noqa: E402
from tflite_torch import TFLiteModule, compare  # noqa: E402

PREFIX = "net.params."
FB = type("FB", (), {n: importlib.import_module(f"tflite.{n}")
                     for n in ("Buffer", "Tensor", "Operator", "SubGraph", "OperatorCode", "Metadata", "Model")})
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


def traced_shapes(net):
    """{tensor: shape} of every activation of net (a TFLiteModule) run on one zero input of the graph's input size."""
    size = getattr(net, "size", 256)
    x = torch.zeros(1, size, size, 3)
    net.batch, env = 1, {net.inputs[0]: x}
    with torch.no_grad():
        for name, ins, outs, o in net.ops:
            env[outs[0]] = getattr(net, f"op_{name.lower()}")([net.tensor(env, i) if i >= 0 else None for i in ins], o)
    return {i: tuple(v.shape) for i, v in env.items()}


def copy_options(b, name, opts):
    """Write opts (a builtin options table reader) again through b, field by field from its module's Add* functions."""
    mod = sys.modules[type(opts).__module__]
    adds = [f[3:] for f in dir(mod) if f.startswith("Add") and hasattr(opts, f[3:])]
    vectors = {f: b.CreateNumpyVector(getattr(opts, f + "AsNumpy")().astype(np.int32)) for f in adds
               if hasattr(opts, f + "AsNumpy") and not getattr(opts, f + "IsNone")()}
    mod.Start(b)
    for f in adds:
        if f in vectors:
            getattr(mod, "Add" + f)(b, vectors[f])
        elif not hasattr(opts, f + "AsNumpy"):
            getattr(mod, "Add" + f)(b, getattr(opts, f)())
    return mod.End(b)


def rebuild(net, source, half=True):
    """The tflite at source with net's (a thinned TFLiteModule's) shapes and weights, every other field kept. With half,
    float32 conv weights and biases are stored as float16 behind a DEQUANTIZE, as selfie_segmenter stores its weights.
    Tensors other than the input and output are renamed t<index>: multiclass's names (op paths joined by ;) are 72 KB."""
    m = tflite.Model.GetRootAsModel(source.read_bytes(), 0)
    g = m.Subgraphs(0)
    act = traced_shapes(net)
    npdt = {tflite.TensorType.FLOAT32: np.float32, tflite.TensorType.FLOAT16: np.float16, tflite.TensorType.INT32: np.int32}
    buffers = [m.Buffers(j).DataAsNumpy() for j in range(m.BuffersLength())]
    buffers = [x.tobytes() if isinstance(x, np.ndarray) else b"" for x in buffers]
    tensors = []
    for i in range(g.TensorsLength()):
        t = g.Tensors(i)
        v = net.params[str(i)].detach().cpu().numpy() if str(i) in net.params else \
            np.asarray(getattr(net, f"const{i}")) if hasattr(net, f"const{i}") else None
        if v is not None:
            buffers[t.Buffer()] = v.astype(npdt[t.Type()]).tobytes()
        shape = v.shape if v is not None else act.get(i, tuple(t.ShapeAsNumpy()))
        sig = None if t.ShapeSignatureIsNone() else [-1 if o == -1 else n for o, n in zip(t.ShapeSignatureAsNumpy(), shape)]
        name = t.Name() if i in (*g.InputsAsNumpy(), *g.OutputsAsNumpy()) else f"t{i}".encode()
        tensors.append({"name": name, "shape": shape, "sig": sig, "type": t.Type(), "buffer": t.Buffer()})
    while hasattr(net, f"const{len(tensors)}"):  # shape constants a resized net added (MulticlassPerson.resize)
        v = np.asarray(getattr(net, f"const{len(tensors)}"), np.int32)
        buffers.append(v.tobytes())
        tensors.append({"name": f"t{len(tensors)}".encode(), "shape": v.shape, "sig": None, "type": tflite.TensorType.INT32,
                        "buffer": len(buffers) - 1})
    codes = [(c.DeprecatedBuiltinCode(), c.BuiltinCode(), c.Version(), c.CustomCode())
             for c in (m.OperatorCodes(j) for j in range(m.OperatorCodesLength()))]
    assert len(net.ops) == g.OperatorsLength(), "net does not run the source graph's operators"
    ops = [(op.OpcodeIndex(), [int(i) for i in ins], list(op.OutputsAsNumpy()), op.BuiltinOptionsType(),
            op.CustomOptionsAsNumpy().tobytes() if isinstance(opts, tuple) else opts, name)
           for op, (name, ins, _, opts) in zip((g.Operators(k) for k in range(g.OperatorsLength())), net.ops)]
    if half:
        deq = tflite.BuiltinOperator.DEQUANTIZE
        codes.append((deq, deq, 1, None))
        buffers.append(b"")
        empty, weights = len(buffers) - 1, set()
        for code, ins, _, _, _, name in ops:
            if name in ("CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV"):
                weights |= {i for i in ins[1:] if i >= 0 and tensors[i]["type"] == tflite.TensorType.FLOAT32 and buffers[tensors[i]["buffer"]]}
        for i in sorted(weights):
            t = tensors[i]
            buffers.append(np.frombuffer(buffers[t["buffer"]], np.float32).astype(np.float16).tobytes())
            tensors.append(dict(t, name=t["name"] + b"/float16", type=tflite.TensorType.FLOAT16, buffer=len(buffers) - 1))
            buffers[t["buffer"]], t["buffer"] = b"", empty
            ops.insert(0, (len(codes) - 1, [len(tensors) - 1], [i], 0, None, "DEQUANTIZE"))

    return serialize(m, source, buffers, tensors, ops, codes, g.InputsAsNumpy(), g.OutputsAsNumpy())


def serialize(m, source, buffers, tensors, ops, codes, inputs, outputs):
    """A one-subgraph tflite of these parts, with the name, version, description and metadata of m (the model at source).
    An op's options are a reader to copy, the bytes of a custom op's options, or a function that writes them to a builder."""
    g = m.Subgraphs(0)
    b = flatbuffers.Builder(1 << 20)
    vec = lambda xs: b.CreateNumpyVector(np.asarray(xs, np.int32))

    def table_vector(start, items):
        start(b, len(items))
        for x in reversed(items):
            b.PrependUOffsetTRelative(x)
        return b.EndVector()

    def buffer(raw):
        d = None
        if raw:
            b.StartVector(1, len(raw), 16)
            b.head -= len(raw)
            b.Bytes[b.head:b.head + len(raw)] = raw
            d = b.EndVector()
        FB.Buffer.Start(b)
        if d is not None:
            FB.Buffer.AddData(b, d)
        return FB.Buffer.End(b)

    def tensor(t):
        name, shp = b.CreateString(t["name"]), vec(t["shape"])
        sig = None if t["sig"] is None else vec(t["sig"])
        FB.Tensor.Start(b)
        FB.Tensor.AddShape(b, shp)
        if sig is not None:
            FB.Tensor.AddShapeSignature(b, sig)
        FB.Tensor.AddType(b, t["type"])
        FB.Tensor.AddBuffer(b, t["buffer"])
        FB.Tensor.AddName(b, name)
        return FB.Tensor.End(b)

    def operator(code, ins, outs, otype, opts, name):
        custom = b.CreateNumpyVector(np.frombuffer(opts, np.uint8)) if isinstance(opts, bytes) else None
        o = None if opts is None or custom is not None else opts(b) if callable(opts) else copy_options(b, name, opts)
        iv, ov = vec(ins), vec(outs)
        FB.Operator.Start(b)
        FB.Operator.AddOpcodeIndex(b, code)
        FB.Operator.AddInputs(b, iv)
        FB.Operator.AddOutputs(b, ov)
        if o is not None:
            FB.Operator.AddBuiltinOptionsType(b, otype)
            FB.Operator.AddBuiltinOptions(b, o)
        if custom is not None:
            FB.Operator.AddCustomOptions(b, custom)
        return FB.Operator.End(b)

    def opcode(dep, code, version, custom):
        c = b.CreateString(custom) if custom else None
        FB.OperatorCode.Start(b)
        FB.OperatorCode.AddDeprecatedBuiltinCode(b, min(dep, 127))
        FB.OperatorCode.AddBuiltinCode(b, code)
        FB.OperatorCode.AddVersion(b, version)
        if c is not None:
            FB.OperatorCode.AddCustomCode(b, c)
        return FB.OperatorCode.End(b)

    def metadata(md):
        name = b.CreateString(md.Name())
        FB.Metadata.Start(b)
        FB.Metadata.AddName(b, name)
        FB.Metadata.AddBuffer(b, md.Buffer())
        return FB.Metadata.End(b)

    bv = table_vector(FB.Model.StartBuffersVector, [buffer(x) for x in buffers])
    tv = table_vector(FB.SubGraph.StartTensorsVector, [tensor(t) for t in tensors])
    ov = table_vector(FB.SubGraph.StartOperatorsVector, [operator(*op) for op in ops])
    gin, gout, gname = vec(inputs), vec(outputs), b.CreateString(g.Name() or b"")
    FB.SubGraph.Start(b)
    FB.SubGraph.AddTensors(b, tv)
    FB.SubGraph.AddInputs(b, gin)
    FB.SubGraph.AddOutputs(b, gout)
    FB.SubGraph.AddOperators(b, ov)
    FB.SubGraph.AddName(b, gname)
    sv = table_vector(FB.Model.StartSubgraphsVector, [FB.SubGraph.End(b)])
    cv = table_vector(FB.Model.StartOperatorCodesVector, [opcode(*c) for c in codes])
    mv = table_vector(FB.Model.StartMetadataVector, [metadata(m.Metadata(j)) for j in range(m.MetadataLength())])
    desc = b.CreateString(m.Description() or b"")
    FB.Model.Start(b)
    FB.Model.AddVersion(b, m.Version())
    FB.Model.AddOperatorCodes(b, cv)
    FB.Model.AddSubgraphs(b, sv)
    FB.Model.AddDescription(b, desc)
    FB.Model.AddBuffers(b, bv)
    FB.Model.AddMetadata(b, mv)
    b.Finish(FB.Model.End(b), file_identifier=b"TFL3")
    return with_associated_files(bytes(b.Output()), source)


def with_associated_files(flat, source):
    """flat followed by a zip of the files packed after source's flatbuffer (MediaPipe reads labels.txt from there)."""
    try:
        old = zipfile.ZipFile(source)
    except zipfile.BadZipFile:
        return flat
    out = io.BytesIO(flat)
    with zipfile.ZipFile(out, "a") as z:
        for info in old.infolist():
            z.writestr(info, old.read(info))
    return out.getvalue()


def widened(source, first_trainable, factor):
    """A TFLiteModule of source, final LOGISTIC kept, with the shapes of a --widen run (train/widen.py)."""
    from prune import tensor_shapes
    from widen import widen
    net = TFLiteModule(source).eval()
    widen(net, tensor_shapes(source), first_trainable, factor)
    return net


def check(state, source, out, images, net=None):
    if net is None:
        net = TFLiteModule(source).eval()
        net.params.load_state_dict({k[len(PREFIX):]: v for k, v in state.items()})
    worst, agree = 0.0, []
    for _, diff, a in compare(net, out, images):
        worst = max(worst, float(diff.max()))
        agree.append(a)
    print(f"{len(images)} images: max |torch - mediapipe| {worst:.2e}, agreement min {min(agree):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("images", nargs="*")
    ap.add_argument("--logit-bias", type=float, default=0.0)
    a = ap.parse_args()
    run, out, images = a.run, a.out, a.images
    state = torch.load(run / "student.pt", map_location="cpu")
    if "prev.weight" in state:
        prev = {"weight": state.pop("prev.weight").flatten().tolist(), "bias": state.pop("prev.bias").tolist()}
        out.with_suffix(".prev.json").write_text(json.dumps(prev) + "\n")
    args = json.loads((run / "history.json").read_text())["args"]
    branch = bool(args.get("hand_branch"))
    source = TFLITE["selfie_segmenter" if branch else args["init"]]
    if branch:
        last = {"weight": state["out.weight"].flatten().tolist(), "bias": (state["out.bias"] + a.logit_bias).tolist()}
        out.with_suffix(".branch.json").write_text(json.dumps(last) + "\n")
        state = {k[len("branch."):]: v for k, v in state.items() if k.startswith("branch." + PREFIX)}
    elif a.logit_bias:
        assert args["init"] == "selfie_segmenter", "--logit-bias needs a model with one person logit"
        last = max((k for k in state if k.startswith(PREFIX)), key=lambda k: int(k[len(PREFIX):]))
        assert state[last].shape == (1,), f"{last} is not the bias of a one-channel output"
        state[last] = state[last] + a.logit_bias
    net = None
    if args.get("widen"):
        net = widened(source, args["freeze_first"], args["widen"])
        net.params.load_state_dict({k[len(PREFIX):]: v for k, v in state.items()})
        out.write_bytes(rebuild(net, source))
        print(f"wrote {out} ({out.stat().st_size} bytes), rebuilt with the widened shapes of {run}")
    else:
        data, n = export(state, source)
        out.write_bytes(data)
        print(f"wrote {out} with {n} tensors from {run}")
    if images:
        check(state, source, out, images, net)


if __name__ == "__main__":
    main()
