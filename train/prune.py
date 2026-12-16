"""Thin a TFLiteModule's channels in place, keeping its pretrained weights for the channels that stay (#316).

Every activation's last dim is a channel space. Ops tie spaces together: a conv's input space to its weight's in-axis,
its output space to the weight's out-axis and bias, an ADD or MUL's operands to each other, a RESHAPE or TRANSPOSE that
folds image blocks into channels (128 <-> 512) to its input. Each tied group keeps one index set, chosen by the L1 norm
of the weights along each channel, so a residual stream keeps the same channels at every ADD.

usage: .venv/bin/python -I train/prune.py RATIO [MIN]  -> parameter count of multiclass thinned to RATIO and the
largest error of the unthinned path (a ratio-1 check that the grouping covers every weight)
"""
import sys

import numpy as np
import torch
import torch.nn as nn

WEIGHT_AXES = {"CONV_2D": (0, 3), "DEPTHWISE_CONV_2D": (3, 3), "TRANSPOSE_CONV": (0, 3),
               "Convolution2DTransposeBias": (0, 3)}
PASS = {"RESHAPE", "TRANSPOSE", "SOFTMAX", "SUM", "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR", "RELU", "HARD_SWISH",
        "LOGISTIC", "AVERAGE_POOL_2D", "MEAN", "MEAN_GLOBAL"}


def dequantized(net):
    """{DEQUANTIZE output: its float16 parameter's tensor}"""
    return {outs[0]: ins[0] for name, ins, outs, _ in net.ops if name == "DEQUANTIZE"}


def channel_groups(net, shapes):
    """Union-find over slots (key, axis): ("t", tensor) for an activation's last dim, ("p", param) for a weight axis.
    shapes maps an activation tensor to its shape. Returns {root: [slot, ...]}."""
    parent = {}

    def find(s):
        parent.setdefault(s, s)
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    def union(a, b):
        parent[find(a)] = find(b)

    src = dequantized(net)
    param = lambda t: src.get(t, t)
    last = lambda t: int(shapes[t][-1])
    for name, ins, outs, _ in net.ops:
        out = ("t", outs[0], -1)
        if name in WEIGHT_AXES:
            o_ax, i_ax = WEIGHT_AXES[name]
            x, w, b = (ins[2], ins[1], ins[3] if len(ins) > 3 else -1) if name == "TRANSPOSE_CONV" else \
                (ins[0], ins[1], ins[2] if len(ins) > 2 else -1)
            union(("t", x, -1), ("p", param(w), i_ax))
            union(out, ("p", param(w), o_ax))
            if b >= 0:
                union(out, ("p", param(b), 0))
        elif name in ("ADD", "MUL"):
            for t in ins:
                if str(param(t)) in net.params:
                    if net.params[str(param(t))].dim() == 1 and len(net.params[str(param(t))]) > 1:
                        union(out, ("p", param(t), 0))
                elif last(t) == last(outs[0]):
                    union(out, ("t", t, -1))
        elif name in PASS:
            a, b = last(ins[0]), last(outs[0])
            if min(a, b) > 1 and max(a, b) % min(a, b) == 0:
                union(("t", ins[0], -1), out)
        elif name != "DEQUANTIZE":
            raise ValueError(f"no channel rule for {name}")
    groups = {}
    for s in list(parent):
        groups.setdefault(find(s), []).append(s)
    return groups


def prune(net, shapes, ratio, minimum=96, multiple=8):
    """Keep round(ratio * C) channels (a multiple of `multiple`) of each tied group of C >= minimum channels that holds a
    weight and is neither the graph's input nor its output. C is the group's size in the source graph, so calling this
    again with a smaller ratio thins further and ends at the same shapes as one call. shapes is the source graph's.
    Returns {group size: kept}."""
    io = {("t", net.inputs[0], -1), ("t", net.outputs[0], -1)}
    kept, share = {}, {}
    for slots in channel_groups(net, shapes).values():
        ws = [(int(k), ax) for kind, k, ax in slots if kind == "p"]
        if not ws or io & set(slots):
            continue
        size = net.params[str(ws[0][0])].shape[ws[0][1]]
        assert all(net.params[str(k)].shape[ax] == size for k, ax in ws), f"group {slots} mixes sizes"
        source = net.__dict__.setdefault("source_sizes", {}).setdefault(min(ws), size)
        k = max(multiple, int(round(source * ratio / multiple)) * multiple)
        if source < minimum or k >= size:
            continue
        score = torch.zeros(size, device=net.params[str(ws[0][0])].device)
        for key, ax in ws:
            w = net.params[str(key)].detach().abs().movedim(ax, 0).reshape(size, -1).sum(1)
            score += w / w.mean().clamp_min(1e-12)
        idx = torch.sort(torch.topk(score, k).indices).values
        for key, ax in ws:
            net.params[str(key)] = nn.Parameter(net.params[str(key)].detach().index_select(ax, idx).clone())
        kept[source] = k
        share.update({s[1]: (k, size) for s in slots if s[0] == "t"})
        for kind, t, _ in slots:
            if kind == "t":
                before = net.__dict__.setdefault("kept_channels", {}).get(t)
                net.kept_channels[t] = idx if before is None else before[idx.to(before.device)]
    original = {}
    for name, ins, outs, _ in net.ops:
        c = {"RESHAPE": ins[1] if len(ins) > 1 else None, "TRANSPOSE_CONV": ins[0]}.get(name)
        if c is None or outs[0] not in share:
            continue
        shape = original.setdefault(c, getattr(net, f"const{c}").copy()).copy()
        k, size = share[outs[0]]
        shape[-1] = shape[-1] * k // size
        setattr(net, f"const{c}", shape)
    return kept


def tensor_shapes(path):
    import tflite
    g = tflite.Model.GetRootAsModel(open(path, "rb").read(), 0).Subgraphs(0)
    return {i: tuple(int(v) for v in g.Tensors(i).ShapeAsNumpy()) for i in range(g.TensorsLength())}


def main():
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from run import TFLITE, MulticlassPerson
    ratio, minimum = float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 96
    shapes = tensor_shapes(TFLITE["multiclass"])
    full, net = MulticlassPerson().eval(), MulticlassPerson().eval()
    x = torch.rand(2, 3, 256, 256) * 2 - 1
    with torch.no_grad():
        ref = full(x)
        prune(net.net, shapes, 1.0, minimum)
        print(f"ratio 1: max |diff| {(net(x) - ref).abs().max():.2e}")
        net = MulticlassPerson().eval()
        kept = prune(net.net, shapes, ratio, minimum)
        y = net(x)
    n = sum(p.numel() for p in net.parameters())
    print(f"ratio {ratio}: kept {dict(sorted(kept.items()))}, {n} params ({n * 2 / 1e6:.2f} MB as float16), "
          f"output {tuple(y.shape)}, agreement with full {((y > 0) == (ref > 0)).float().mean():.4f}")


if __name__ == "__main__":
    main()
