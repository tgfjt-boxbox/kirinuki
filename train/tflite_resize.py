"""Rewrite a selfie_segmenter-shaped TFLite model (one square size in and out) to take and return SIZE x SIZE.

The graph is convolutional except for size integers: activation shapes, the global AVERAGE_POOL_2D filters and strides,
and the RESIZE_BILINEAR size constants. They are patched in place, so the weights, the metadata and the file length
stay the same. SIZE must keep every feature map an integer size (a multiple of 16 for a model built at 256; a
model already at 384, as npm/kirinuki.tflite is, goes back to 256 and on to 512 because each of its sizes is a multiple
of 3).

usage: .venv/bin/python -I train/tflite_resize.py IN.tflite OUT.tflite SIZE
"""
import struct
import sys

import tflite

OP = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith("_")}
SIZE_FREE = {"CONV_2D", "DEPTHWISE_CONV_2D", "DEQUANTIZE", "RELU", "HARD_SWISH", "LOGISTIC", "ADD", "MUL",
             "Convolution2DTransposeBias"}
TENSOR_SHAPE, TENSOR_SHAPE_SIGNATURE, BUFFER_DATA = 4, 18, 4
POOL_STRIDE_W, POOL_STRIDE_H, POOL_FILTER_W, POOL_FILTER_H = 6, 8, 10, 12


def scaled(v, size, src=256):
    assert v * size % src == 0, f"{v} * {size} / {src} is not an integer"
    return v * size // src


def int32_vector(tab, slot):
    o = tab.Offset(slot)
    return [tab.Vector(o) + 4 * j for j in range(tab.VectorLen(o))] if o else []


def patches(buf, size, src=256):
    """Yield (byte offset, new int32) for every size integer in the graph."""
    model = tflite.Model.GetRootAsModel(buf, 0)
    assert model.SubgraphsLength() == 1, "only one subgraph is handled"
    g = model.Subgraphs(0)
    read = lambda pos: struct.unpack_from("<i", buf, pos)[0]
    weights = set()
    counts = {"activation shape dims": 0, "pool fields": 0, "resize sizes": 0}
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        name = OP[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        if name == "CUSTOM":
            name = code.CustomCode().decode()
        ins = op.InputsAsNumpy()
        if name == "DEQUANTIZE":
            weights.add(int(op.OutputsAsNumpy()[0]))
        elif name == "AVERAGE_POOL_2D":
            opts = tflite.Pool2DOptions()
            opts.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            hw = g.Tensors(int(ins[0])).ShapeAsNumpy()[1:3]
            assert (opts.FilterHeight(), opts.FilterWidth()) == (opts.StrideH(), opts.StrideW()) == tuple(hw), \
                f"pool {i} is not global"
            for slot in (POOL_STRIDE_W, POOL_STRIDE_H, POOL_FILTER_W, POOL_FILTER_H):
                o = opts._tab.Offset(slot)
                assert o, f"pool {i} field {slot} is absent (schema default) and cannot be patched in place"
                yield opts._tab.Pos + o, scaled(read(opts._tab.Pos + o), size, src)
                counts["pool fields"] += 1
        elif name == "RESIZE_BILINEAR":
            b = model.Buffers(g.Tensors(int(ins[1])).Buffer())
            assert b.DataLength() == 8, f"resize {i} size is not a constant int32[2]"
            start = b._tab.Vector(b._tab.Offset(BUFFER_DATA))
            for pos in (start, start + 4):
                yield pos, scaled(read(pos), size, src)
                counts["resize sizes"] += 1
        else:
            assert name in SIZE_FREE, f"op {i} {name} is not known to be free of size constants"
    for i in range(g.TensorsLength()):
        t = g.Tensors(i)
        if model.Buffers(t.Buffer()).DataLength() or i in weights or t.ShapeLength() != 4:
            continue
        for slot in (TENSOR_SHAPE, TENSOR_SHAPE_SIGNATURE):
            dims = int32_vector(t._tab, slot)
            if dims and (read(dims[1]), read(dims[2])) != (1, 1):
                for pos in dims[1:3]:
                    yield pos, scaled(read(pos), size, src)
                    counts["activation shape dims"] += 1
    print(counts)


def main():
    in_path, dst, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
    buf = open(in_path, "rb").read()
    g = tflite.Model.GetRootAsModel(buf, 0).Subgraphs(0)
    sides = {tuple(g.Tensors(int(t)).ShapeAsNumpy()[1:3]) for t in (g.Inputs(0), g.Outputs(0))}
    assert len(sides) == 1 and len(set(sides.pop())) == 1, "the input and the output are not one square size"
    src = int(g.Tensors(int(g.Inputs(0))).ShapeAsNumpy()[1])
    out = bytearray(buf)
    for pos, v in patches(buf, size, src):
        struct.pack_into("<i", out, pos, v)
    open(dst, "wb").write(out)


if __name__ == "__main__":
    main()
