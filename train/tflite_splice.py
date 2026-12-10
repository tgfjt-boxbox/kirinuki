"""Write a --extra run (#250) as a tflite: the trained selfie_segmenter weights in place (train/tflite_export.py), then the
whole flatbuffer rebuilt with each EXTRA block spliced in after its tensor as DEQUANTIZE'd float16 weights,
CONV_2D(RELU) -> DEPTHWISE_CONV_2D(RELU) -> CONV_2D -> ADD. Later readers of the tensor read the ADD output.
The associated files zipped after the flatbuffer (labels.txt, which the MediaPipe web runtime requires) are re-appended.
The size constants of a 384 run are rewritten afterwards with train/tflite_resize.py.

usage (from kirinuki/): .venv/bin/python -I train/tflite_splice.py RUN_DIR OUT_256.tflite
"""
import io
import json
import zipfile
import sys
from pathlib import Path

import flatbuffers
import numpy as np
import tflite
import torch

sys.path.insert(0, "train")
from run import EXTRA, TFLITE  # noqa: E402
from tflite_export import export  # noqa: E402

B = tflite
CODE = {"ADD": 0, "CONV_2D": 3, "DEPTHWISE_CONV_2D": 4, "DEQUANTIZE": 6}
OPT = B.BuiltinOptions


def read_options(op):
    """(BuiltinOptions type, dict of fields) of op, read with the generated accessors."""
    t = op.BuiltinOptionsType()
    if t == OPT.NONE:
        return t, None
    cls = {OPT.Conv2DOptions: B.Conv2DOptions, OPT.DepthwiseConv2DOptions: B.DepthwiseConv2DOptions,
           OPT.AddOptions: B.AddOptions, OPT.MulOptions: B.MulOptions, OPT.Pool2DOptions: B.Pool2DOptions,
           OPT.ResizeBilinearOptions: B.ResizeBilinearOptions, OPT.HardSwishOptions: None,
           OPT.DequantizeOptions: None}[t]
    if cls is None:
        return t, {}
    o = cls()
    tab = op.BuiltinOptions()
    o.Init(tab.Bytes, tab.Pos)
    fields = {"Conv2DOptions": ["Padding", "StrideW", "StrideH", "FusedActivationFunction", "DilationWFactor", "DilationHFactor"],
              "DepthwiseConv2DOptions": ["Padding", "StrideW", "StrideH", "DepthMultiplier", "FusedActivationFunction",
                                         "DilationWFactor", "DilationHFactor"],
              "AddOptions": ["FusedActivationFunction"], "MulOptions": ["FusedActivationFunction"],
              "Pool2DOptions": ["Padding", "StrideW", "StrideH", "FilterWidth", "FilterHeight", "FusedActivationFunction"],
              "ResizeBilinearOptions": ["AlignCorners", "HalfPixelCenters"]}[cls.__name__]
    return t, {f: getattr(o, f)() for f in fields}


def write_options(b, t, fields):
    if fields is None:
        return None
    name = {OPT.Conv2DOptions: "Conv2DOptions", OPT.DepthwiseConv2DOptions: "DepthwiseConv2DOptions",
            OPT.AddOptions: "AddOptions", OPT.MulOptions: "MulOptions", OPT.Pool2DOptions: "Pool2DOptions",
            OPT.ResizeBilinearOptions: "ResizeBilinearOptions", OPT.HardSwishOptions: "HardSwishOptions",
            OPT.DequantizeOptions: "DequantizeOptions"}[t]
    getattr(B, f"{name}Start")(b)
    for f, v in fields.items():
        getattr(B, f"{name}Add{f}")(b, v)
    return getattr(B, f"{name}End")(b)


def vector(b, start, items, prepend):
    start(b, len(items))
    for x in reversed(items):
        prepend(x)
    return b.EndVector()


def splice(data, blocks):
    """data: tflite bytes. blocks: {tensor index: [(expand_w, expand_b, dw_w, dw_b, proj_w, proj_b, dilation), ...]}
    with weights already in TFLite layout (OHWI conv, 1HWC depthwise)."""
    m = B.Model.GetRootAsModel(data, 0)
    g = m.Subgraphs(0)
    buffers = [m.Buffers(i).DataAsNumpy() for i in range(m.BuffersLength())]
    buffers = [x.tobytes() if isinstance(x, np.ndarray) else b"" for x in buffers]
    tensors = []
    for i in range(g.TensorsLength()):
        t = g.Tensors(i)
        tensors.append({"name": t.Name(), "shape": list(t.ShapeAsNumpy()), "type": t.Type(), "buffer": t.Buffer()})
    ops = []
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        t, fields = read_options(op)
        custom = op.CustomOptionsAsNumpy().tobytes() if op.CustomOptionsLength() else None
        ops.append({"code": op.OpcodeIndex(), "in": list(op.InputsAsNumpy()), "out": list(op.OutputsAsNumpy()),
                    "opt": (t, fields), "custom": custom})
    codes = {max(m.OperatorCodes(i).BuiltinCode(), m.OperatorCodes(i).DeprecatedBuiltinCode()): i
             for i in range(m.OperatorCodesLength()) if m.OperatorCodes(i).CustomCode() is None}

    def const(arr):
        buffers.append(arr.astype("<f2").tobytes())
        tensors.append({"name": f"x10_w{len(tensors)}".encode(), "shape": list(arr.shape), "type": B.TensorType.FLOAT16,
                        "buffer": len(buffers) - 1})
        half = len(tensors) - 1
        tensors.append({"name": f"x10_w{len(tensors)}_f32".encode(), "shape": list(arr.shape), "type": B.TensorType.FLOAT32,
                        "buffer": 0})
        return half, len(tensors) - 1

    def act(shape):
        tensors.append({"name": f"x10_a{len(tensors)}".encode(), "shape": shape, "type": B.TensorType.FLOAT32, "buffer": 0})
        return len(tensors) - 1

    new_ops, rename = [], {}
    for op in ops:
        op = dict(op, **{"in": [rename.get(i, i) for i in op["in"]]})
        new_ops.append(op)
        src = op["out"][0]
        if src not in blocks:
            continue
        shape = tensors[src]["shape"]
        x = src
        for ew, eb, dw, db, pw, pb, d in blocks[src]:
            ins = []
            for arr in (ew, eb, dw, db, pw, pb):
                half, f32 = const(arr)
                new_ops.append({"code": codes[CODE["DEQUANTIZE"]], "in": [half], "out": [f32], "opt": (OPT.NONE, None), "custom": None})
                ins.append(f32)
            e = ew.shape[0]
            conv = {"Padding": B.Padding.SAME, "StrideW": 1, "StrideH": 1, "DilationWFactor": 1, "DilationHFactor": 1}
            h1, h2, h3, y = act(shape[:3] + [e]), act(shape[:3] + [e]), act(shape), act(shape)
            new_ops += [
                {"code": codes[CODE["CONV_2D"]], "in": [x, ins[0], ins[1]], "out": [h1], "custom": None,
                 "opt": (OPT.Conv2DOptions, dict(conv, FusedActivationFunction=B.ActivationFunctionType.RELU))},
                {"code": codes[CODE["DEPTHWISE_CONV_2D"]], "in": [h1, ins[2], ins[3]], "out": [h2], "custom": None,
                 "opt": (OPT.DepthwiseConv2DOptions, dict(conv, DepthMultiplier=1, DilationWFactor=d, DilationHFactor=d,
                                                         FusedActivationFunction=B.ActivationFunctionType.RELU))},
                {"code": codes[CODE["CONV_2D"]], "in": [h2, ins[4], ins[5]], "out": [h3], "custom": None,
                 "opt": (OPT.Conv2DOptions, dict(conv, FusedActivationFunction=B.ActivationFunctionType.NONE))},
                {"code": codes[CODE["ADD"]], "in": [x, h3], "out": [y], "custom": None,
                 "opt": (OPT.AddOptions, {"FusedActivationFunction": B.ActivationFunctionType.NONE})},
            ]
            x = y
        rename[src] = x
    outputs = [rename.get(i, i) for i in g.OutputsAsNumpy()]

    b = flatbuffers.Builder(len(data) * 2)
    buf_offs = []
    for raw in buffers:
        if raw:
            b.StartVector(1, len(raw), 16)
            b.head = b.head - len(raw)
            b.Bytes[b.head:b.head + len(raw)] = raw
            vec = b.EndVector()
        B.BufferStart(b)
        if raw:
            B.BufferAddData(b, vec)
        buf_offs.append(B.BufferEnd(b))
    t_offs = []
    for t in tensors:
        name = b.CreateString(t["name"])
        shape = vector(b, B.TensorStartShapeVector, t["shape"], lambda v: b.PrependInt32(int(v)))
        B.TensorStart(b)
        B.TensorAddShape(b, shape)
        B.TensorAddType(b, t["type"])
        B.TensorAddBuffer(b, t["buffer"])
        B.TensorAddName(b, name)
        t_offs.append(B.TensorEnd(b))
    op_offs = []
    for op in new_ops:
        ins = vector(b, B.OperatorStartInputsVector, op["in"], lambda v: b.PrependInt32(int(v)))
        outs = vector(b, B.OperatorStartOutputsVector, op["out"], lambda v: b.PrependInt32(int(v)))
        opt = write_options(b, *op["opt"])
        custom = b.CreateByteVector(op["custom"]) if op["custom"] is not None else None
        B.OperatorStart(b)
        B.OperatorAddOpcodeIndex(b, op["code"])
        B.OperatorAddInputs(b, ins)
        B.OperatorAddOutputs(b, outs)
        if opt is not None:
            B.OperatorAddBuiltinOptionsType(b, op["opt"][0])
            B.OperatorAddBuiltinOptions(b, opt)
        if custom is not None:
            B.OperatorAddCustomOptions(b, custom)
        op_offs.append(B.OperatorEnd(b))
    tv = vector(b, B.SubGraphStartTensorsVector, t_offs, b.PrependUOffsetTRelative)
    ov = vector(b, B.SubGraphStartOperatorsVector, op_offs, b.PrependUOffsetTRelative)
    iv = vector(b, B.SubGraphStartInputsVector, list(g.InputsAsNumpy()), lambda v: b.PrependInt32(int(v)))
    outv = vector(b, B.SubGraphStartOutputsVector, outputs, lambda v: b.PrependInt32(int(v)))
    gname = b.CreateString(g.Name())
    B.SubGraphStart(b)
    B.SubGraphAddTensors(b, tv)
    B.SubGraphAddOperators(b, ov)
    B.SubGraphAddInputs(b, iv)
    B.SubGraphAddOutputs(b, outv)
    B.SubGraphAddName(b, gname)
    sub = B.SubGraphEnd(b)
    code_offs = []
    for i in range(m.OperatorCodesLength()):
        c = m.OperatorCodes(i)
        cc = b.CreateString(c.CustomCode()) if c.CustomCode() is not None else None
        B.OperatorCodeStart(b)
        B.OperatorCodeAddDeprecatedBuiltinCode(b, c.DeprecatedBuiltinCode())
        B.OperatorCodeAddBuiltinCode(b, c.BuiltinCode())
        B.OperatorCodeAddVersion(b, c.Version())
        if cc is not None:
            B.OperatorCodeAddCustomCode(b, cc)
        code_offs.append(B.OperatorCodeEnd(b))
    meta_offs = []
    for i in range(m.MetadataLength()):
        md = m.Metadata(i)
        n = b.CreateString(md.Name())
        B.MetadataStart(b)
        B.MetadataAddName(b, n)
        B.MetadataAddBuffer(b, md.Buffer())
        meta_offs.append(B.MetadataEnd(b))
    cv = vector(b, B.ModelStartOperatorCodesVector, code_offs, b.PrependUOffsetTRelative)
    sv = vector(b, B.ModelStartSubgraphsVector, [sub], b.PrependUOffsetTRelative)
    bv = vector(b, B.ModelStartBuffersVector, buf_offs, b.PrependUOffsetTRelative)
    mv = vector(b, B.ModelStartMetadataVector, meta_offs, b.PrependUOffsetTRelative)
    mbv = vector(b, B.ModelStartMetadataBufferVector, list(m.MetadataBufferAsNumpy()), lambda v: b.PrependInt32(int(v)))
    desc = b.CreateString(m.Description())
    B.ModelStart(b)
    B.ModelAddVersion(b, m.Version())
    B.ModelAddOperatorCodes(b, cv)
    B.ModelAddSubgraphs(b, sv)
    B.ModelAddDescription(b, desc)
    B.ModelAddBuffers(b, bv)
    B.ModelAddMetadata(b, mv)
    B.ModelAddMetadataBuffer(b, mbv)
    b.Finish(B.ModelEnd(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    args = json.loads((run / "history.json").read_text())["args"]
    state = torch.load(run / "student.pt", map_location="cpu")
    base = {k: v for k, v in state.items() if k.startswith("net.params.")}
    data, _ = export(base, TFLITE["selfie_segmenter"])
    blocks = {}
    for t, (c, ds) in EXTRA[args["extra"]].items():
        blocks[t] = []
        for j, d in enumerate(ds):
            p = lambda n: state[f"extra.{t}.{j}.{n}"].numpy()
            ew, dw, pw = p("expand.weight"), p("dw.weight"), p("project.weight")
            blocks[t].append((ew.transpose(0, 2, 3, 1), p("expand.bias"), dw.transpose(1, 2, 3, 0), p("dw.bias"),
                              pw.transpose(0, 2, 3, 1), p("project.bias"), d))
    out.write_bytes(splice(data, blocks))
    with zipfile.ZipFile(io.BytesIO(TFLITE["selfie_segmenter"].read_bytes())) as src, zipfile.ZipFile(out, "a") as dst:
        for name in src.namelist():
            dst.writestr(name, src.read(name))
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
