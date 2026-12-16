"""Widen the trainable channel groups of a TFLiteModule so that it computes the same function as before (Net2Net, #328).

A group is a set of channel spaces tied by train/prune.py's channel_groups. It widens from C to round(C * factor) when it
holds a weight, is neither the graph's input nor its output, and every weight in it is trainable: with selfie_segmenter's
encoder frozen, the skip connections tie the decoder's main path to the encoder, so only the groups that live inside the
decoder widen. New channels are made by small random conv rows and biases (copies of the channel j mod C for depthwise
filters and 1-d ADD or MUL constants) and read by zero conv columns, so the output does not change until training moves
the zeros.

usage: .venv/bin/python -I train/widen.py FREEZE_FIRST --fit BYTES -> the largest factor (in steps of 1/48, where a
16- or 24-channel group gains 8 channels) whose float16 tflite fits in BYTES
       .venv/bin/python -I train/widen.py FREEZE_FIRST FACTOR... -> for each factor, the widened groups, the parameter
count, the bytes of the float16 tflite (train/tflite_export.py rebuild) and the largest output change at 256 and 384,
in float64: float32 rounds differently once a conv sums over more (zero) inputs
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from prune import PASS, WEIGHT_AXES, channel_groups, dequantized

NEW = {"read": lambda w, n, ax, g: torch.zeros(_extra(w, n, ax)),
       "random": lambda w, n, ax, g: torch.randn(_extra(w, n, ax), generator=g) * w.std().clamp_min(1e-3).item(),
       "copy": lambda w, n, ax, g: w.index_select(ax, torch.arange(n) % w.shape[ax])}


def _extra(w, n, ax):
    shape = list(w.shape)
    shape[ax] = n
    return shape


def roles(net):
    """{("p", param, axis): "read" | "random" | "copy"}: how a widened axis of that weight gets its new entries."""
    src = dequantized(net)
    param = lambda t: src.get(t, t)
    out = {}
    for name, ins, _, _ in net.ops:
        if name in WEIGHT_AXES:
            o_ax, i_ax = WEIGHT_AXES[name]
            w, b = (ins[1], ins[3] if len(ins) > 3 else -1) if name == "TRANSPOSE_CONV" else (ins[1], ins[2] if len(ins) > 2 else -1)
            if name == "DEPTHWISE_CONV_2D":
                out[("p", param(w), o_ax)] = "copy"
            else:
                out[("p", param(w), o_ax)] = "random"
                out[("p", param(w), i_ax)] = "read"
            if b >= 0:
                out[("p", param(b), 0)] = "random"
        elif name in ("ADD", "MUL"):
            for t in ins:
                out.setdefault(("p", param(t), 0), "copy")
    return out


def widen(net, shapes, first_trainable, factor, multiple=8, seed=0):
    """Widen net (a TFLiteModule) in place. first_trainable is the position in net.params of the first weight that is
    not frozen. shapes is the source graph's {tensor: shape}. Returns [(C, new C, maker ops, feature sides), ...] for the
    widened groups; the shapes are a function of the arguments, so a state_dict of one call loads into another."""
    # A 1-channel space does not tie through an elementwise op, so the logit before a final LOGISTIC counts as the output.
    io = {("t", net.inputs[0], -1), ("t", net.outputs[0], -1)} | \
        {("t", ins[0], -1) for name, ins, outs, _ in net.ops if outs[0] == net.outputs[0] and name in PASS}
    order = {int(k): j for j, k in enumerate(net.params.keys())}
    how = roles(net)
    makers = {("t", outs[0], -1): name for name, _, outs, _ in net.ops if name in WEIGHT_AXES}
    g = torch.Generator().manual_seed(seed)
    done = []
    for slots in channel_groups(net, shapes).values():
        ws = [(int(k), ax) for kind, k, ax in slots if kind == "p"]
        if not ws or io & set(slots) or min(order[k] for k, _ in ws) < first_trainable:
            continue
        size = net.params[str(ws[0][0])].shape[ws[0][1]]
        new = max(size, int(round(size * factor / multiple)) * multiple)
        if new == size:
            continue
        for k, ax in sorted(ws):
            w = net.params[str(k)].detach()
            add = NEW[how[("p", k, ax)]](w.cpu(), new - size, ax, g).to(w)
            net.params[str(k)] = nn.Parameter(torch.cat([w, add], ax))
        ts = [s for s in slots if s[0] == "t" and len(shapes[s[1]]) == 4]
        done.append((size, new, sorted({makers[s] for s in ts if s in makers}), sorted({shapes[s[1]][1] for s in ts})))
    return sorted(done, key=lambda d: (-d[3][-1], d[0]))


def macs(net):
    """Multiply-adds of net's convolutions at its input size."""
    from tflite_export import traced_shapes
    act, total = traced_shapes(net), 0
    for name, ins, outs, _ in net.ops:
        if name in WEIGHT_AXES:
            w = act[ins[1]]
            _, h, wd, _ = act[ins[0] if name == "Convolution2DTransposeBias" else outs[0]]
            total += h * wd * math.prod(w)
    return total


def main():
    from prune import tensor_shapes
    from run import TFLITE, SegmenterPerson
    from tflite_export import rebuild
    from tflite_torch import TFLiteModule

    source = TFLITE["selfie_segmenter"]
    shapes = tensor_shapes(source)
    first = int(sys.argv[1])
    if sys.argv[2] == "--fit":
        def size(f):
            net = TFLiteModule(source)
            widen(net, shapes, first, f)
            return len(rebuild(net, source))
        limit, lo, hi = int(sys.argv[3]), 48, 48
        assert size(1) <= limit, "the unwidened model does not fit"
        while size(hi / 48) <= limit:
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if size(mid / 48) <= limit else (lo, mid)
        print(f"largest factor in {limit} bytes: {lo}/48 = {lo / 48:.4f} ({size(lo / 48)} bytes; {hi}/48 takes {size(hi / 48)})")
        return
    factors = [float(f) for f in sys.argv[2:]]
    base = SegmenterPerson().net
    decoder = lambda net: sum(p.numel() for j, p in enumerate(net.params.values()) if j >= first)
    print(f"source: {sum(p.numel() for p in base.parameters())} params, decoder {decoder(base)}, {source.stat().st_size} bytes")
    torch.manual_seed(0)
    x = {s: torch.rand(2, s, s, 3, dtype=torch.float64) for s in (256, 384)}
    for f in factors:
        diffs = []
        for s in (256, 384):
            ref, wide = SegmenterPerson(s).net.eval().double(), SegmenterPerson(s).net.eval()
            groups = widen(wide, shapes, first, f)
            with torch.no_grad():
                diffs.append(float((wide.double()(x[s]) - ref(x[s])).abs().max()))
        net = TFLiteModule(source)
        widen(net, shapes, first, f)
        n = sum(p.numel() for p in net.parameters())
        print(f"factor {f}: {n} params, decoder {decoder(net)}, tflite {len(rebuild(net, source))} bytes, "
              f"{macs(net) / 1e6:.0f} M multiply-adds at 256, "
              f"max |wide - source| 256 {diffs[0]:.1e} 384 {diffs[1]:.1e}")
        for c, new, ops, sides in groups:
            print(f"  {' and '.join(f'{v}x{v}' for v in sides)} {'+'.join(ops)}: {c} -> {new}")


if __name__ == "__main__":
    main()
