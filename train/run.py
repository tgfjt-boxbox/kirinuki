"""Distill the two-pass zoom teacher (#58 masks) into a single-pass student on MPS.

Run through agent/train-mps, which sandboxes this file: no network, writes only under .cache/train-out ($HOME).
Each --data entry is SOURCE:LIST[:LIMIT]. A list line names an image under the source's root; its teacher mask is
.cache/train-data/<source>_<teacher>/<stem>.png (person probability in R; --teacher, default "teacher").
"""
import argparse
import json
import math
import time
from pathlib import Path

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

KIRINUKI = Path(__file__).resolve().parents[1]
ORG = KIRINUKI.parent
OUT = ORG / ".cache/train-out"
sys.path.insert(0, str(KIRINUKI / "train"))
from tflite_torch import TFLiteModule  # noqa: E402


TFLITE = {"multiclass": KIRINUKI / "models/selfie_multiclass_256x256.tflite",
          "selfie_segmenter": KIRINUKI / "models/selfie_segmenter.tflite"}
SOURCES = {
    "hagrid": lambda line: KIRINUKI / "data/hagrid_v1" / line,
    "ep_train": lambda line: KIRINUKI / "data/easyportrait_train/images" / f"{line}.jpg",
    "greenscreen": lambda line: ORG / ".cache/kirinuki/gs/all/frames" / f"{line}.jpg",
    "hpaste2": lambda line: ORG / ".cache/train-data/hpaste2_frames" / f"{line}.jpg",
    "ipn": lambda line: ORG / ".cache/train-data/ipn_frames" / f"{line}.jpg",
    "commons": lambda line: ORG / ".cache/train-data/commons_frames" / f"{line}.jpg",
}


def load_pairs(data, size, teacher):
    images, targets = [], []
    for entry in data:
        source, list_file, *limit = entry.split(":")
        lines = (KIRINUKI / list_file).read_text().split()
        for line in lines[:int(limit[0])] if limit else lines:
            rgb = Image.open(SOURCES[source](line)).convert("RGB").resize((size, size), Image.BILINEAR)
            mask = Image.open(ORG / f".cache/train-data/{source}_{teacher}/{Path(line).stem}.png").convert("RGB").getchannel("R")
            images.append(np.asarray(rgb))
            targets.append(np.asarray(mask.resize((size, size), Image.BILINEAR)))
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(np.stack(targets))[:, None].contiguous()
    return x, y


def load_masks(data, size, teacher, kind="box"):
    """1 where .cache/train-data/<source>_<teacher>_<kind>/<stem>.png is >= 128, else 0. A source with no such dir is all 0.
    kind "box" holds the hand boxes and needs a file per sample; kind "ignore" is sparse (a missing file is all 0)."""
    masks = []
    for entry in data:
        source, list_file, *limit = entry.split(":")
        lines = (KIRINUKI / list_file).read_text().split()
        d = ORG / f".cache/train-data/{source}_{teacher}_{kind}"
        for line in lines[:int(limit[0])] if limit else lines:
            f = d / f"{Path(line).stem}.png"
            have = f.exists() if kind == "ignore" else d.exists()
            masks.append(np.asarray(Image.open(f).resize((size, size), Image.NEAREST)) >= 128 if have else np.zeros((size, size), bool))
    return torch.from_numpy(np.stack(masks))[:, None].to(torch.uint8)


def load_prevs(data, size, teacher):
    """The previous frame's teacher mask from .cache/train-data/<source>_<teacher>_prev/<stem>.png (N1HW uint8) and
    whether a source has one (N bool). Sources without a prev dir get zeros and False: their previous mask is made by
    fake_prev."""
    prevs, has = [], []
    for entry in data:
        source, list_file, *limit = entry.split(":")
        lines = (KIRINUKI / list_file).read_text().split()
        d = ORG / f".cache/train-data/{source}_{teacher}_prev"
        for line in lines[:int(limit[0])] if limit else lines:
            prevs.append(np.asarray(Image.open(d / f"{Path(line).stem}.png").convert("L").resize((size, size), Image.BILINEAR)) if d.exists()
                         else np.zeros((size, size), np.uint8))
            has.append(d.exists())
    return torch.from_numpy(np.stack(prevs))[:, None].contiguous(), torch.tensor(has)


def load_prev_frames(data, size):
    """Frame t-k from .cache/train-data/<source>_prevframes/<stem>.jpg for the samples whose source has that dir (N3HW
    uint8, one row per such sample) and each sample's row in it (-1 for none), for --self-prev (#292)."""
    frames, rows = [], []
    for entry in data:
        source, list_file, *limit = entry.split(":")
        lines = (KIRINUKI / list_file).read_text().split()
        d = ORG / f".cache/train-data/{source}_prevframes"
        for line in lines[:int(limit[0])] if limit else lines:
            f = d / f"{Path(line).stem}.jpg"
            rows.append(len(frames) if f.exists() else -1)
            if f.exists():
                frames.append(np.asarray(Image.open(f).convert("RGB").resize((size, size), Image.BILINEAR)))
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous(), torch.tensor(rows)


def block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Student(nn.Module):
    def __init__(self, width):
        super().__init__()
        w = width
        self.e1, self.e2, self.e3, self.e4 = block(3, w, 2), block(w, 2 * w, 2), block(2 * w, 4 * w, 2), block(4 * w, 8 * w, 2)
        self.d3, self.d2, self.d1 = block(12 * w, 4 * w, 1), block(6 * w, 2 * w, 1), block(3 * w, w, 1)
        self.head = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        d = self.d1(up(self.d2(up(self.d3(up(e4, e3)), e2)), e1))
        return F.interpolate(self.head(d), size=x.shape[-2:], mode="bilinear", align_corners=False)


class MulticlassPerson(nn.Module):
    """selfie_multiclass_256x256 with trainable weights. Returns the person logit: sigmoid of it is 1 - softmax background,
    the person probability eval_person_iou.MODELS takes from multiclass."""

    def __init__(self):
        super().__init__()
        self.net = TFLiteModule(TFLITE["multiclass"])

    def forward(self, x):
        logits = self.net(x.permute(0, 2, 3, 1))
        return (torch.logsumexp(logits[..., 1:], -1) - logits[..., 0])[:, None]


class SegmenterPerson(nn.Module):
    """selfie_segmenter with trainable weights. Returns the person logit, the input of the graph's final LOGISTIC.
    At another input size the graph's size constants (global pools, RESIZE_BILINEAR sizes) follow it, as
    train/tflite_resize.py does to the tflite, so the output is size x size. With widen, the decoder's channel groups whose
    weights all come at or after position first_trainable widen by that factor (train/widen.py, #328)."""

    def __init__(self, size=256, widen=0.0, first_trainable=0):
        super().__init__()
        self.net = TFLiteModule(TFLITE["selfie_segmenter"])
        assert size % 16 == 0, f"selfie_segmenter takes a multiple of 16, not {size}"
        if widen:
            from prune import tensor_shapes
            from widen import widen as widen_net
            widen_net(self.net, tensor_shapes(TFLITE["selfie_segmenter"]), first_trainable, widen)
        if size != 256:
            self.net.size = size
            self.net.ops = [("MEAN_GLOBAL" if n == "AVERAGE_POOL_2D" else n, i, o, opt) for n, i, o, opt in self.net.ops]
            self.net.op_mean_global = lambda a, o: a[0].mean(dim=(1, 2), keepdim=True)
            for n, i, _, _ in self.net.ops:
                if n == "RESIZE_BILINEAR":
                    setattr(self.net, f"const{i[1]}", getattr(self.net, f"const{i[1]}") * size // 256)
        name, ins, _, _ = self.net.ops.pop()
        assert name == "LOGISTIC", f"selfie_segmenter ends in {name}"
        self.net.outputs = [ins[0]]

    def forward(self, x):
        return self.net((x.permute(0, 2, 3, 1) + 1) / 2).permute(0, 3, 1, 2)


class PrevMaskPerson(SegmenterPerson):
    """SegmenterPerson that also takes the previous frame's person probability as a 4th input channel (#273). A 3x3 conv,
    zero at the start, maps it onto the RGB input, the same as a 4th input channel of the first conv. A 3-channel input
    is a first frame: the previous mask is empty."""

    def __init__(self, size=256, widen=0.0, first_trainable=0):
        super().__init__(size, widen, first_trainable)
        self.prev = nn.Conv2d(1, 3, 3, padding=1)
        nn.init.zeros_(self.prev.weight)
        nn.init.zeros_(self.prev.bias)

    def forward(self, x):
        rgb, m = (x[:, :3], x[:, 3:]) if x.shape[1] == 4 else (x, torch.zeros_like(x[:, :1]))
        return super().forward(rgb + self.prev(m))


class HandBranch(nn.Module):
    """Where the hands are, on a grid of size / 8, as a branch of a finished selfie_segmenter run (#372). It shares the run's
    layers up to 1/8 of the input, which stay as they are, and trains its own copy of the coarse layers after them. The run's
    fine decoder is left out, so the branch costs a fraction of a second net. Returns one logit per cell."""
    SHARED, LAST, CHANNELS = 48, 193, 24  # the tensors where the branch starts and ends, and LAST's channels

    def __init__(self, run):
        super().__init__()
        args, state = json.loads((run / "history.json").read_text())["args"], torch.load(run / "student.pt", map_location="cpu")
        self.stem, self.branch = build(args), build(args)
        for part in (self.stem, self.branch):
            part.load_state_dict(state)
        at = [o[2][0] for o in self.stem.net.ops]
        first, last = at.index(self.SHARED) + 1, at.index(self.LAST) + 1
        self.branch.net.inputs, self.branch.net.ops = [self.SHARED], self.branch.net.ops[first:last]
        self.stem.net.outputs, self.stem.net.ops = [self.SHARED], self.stem.net.ops[:first]
        self.branch.net.outputs = [self.LAST]
        self.stem.requires_grad_(False)
        used = {str(i) for _, ins, _, _ in self.branch.net.ops for i in ins}
        for k, p in self.branch.named_parameters():
            p.requires_grad_(k.rsplit(".", 1)[1] in used)
        self.out = nn.Conv2d(self.CHANNELS, 1, 1)

    def forward(self, x):
        return self.out(self.branch.net(self.stem.net((x.permute(0, 2, 3, 1) + 1) / 2)).permute(0, 3, 1, 2))


def fake_prev(y, g, empty=0.15, shift=0.04, scale=0.04, rot=3.0, morph=3, real=None, has=None):
    """A previous-frame mask made from this frame's target y (N1HW in [0, 1]): a random affine move, a random grow or
    shrink by up to `morph` pixels and a blur, or empty for a share `empty` of the batch. Samples with `has` take the
    mask `real` (a real previous frame's) instead of the made one."""
    n, dev = len(y), y.device
    r = lambda lo, hi: (torch.rand(n, generator=g) * (hi - lo) + lo)
    a, k = r(-rot, rot) * math.pi / 180, r(1 - scale, 1 + scale)
    theta = torch.stack([torch.stack([k * torch.cos(a), -k * torch.sin(a), r(-shift, shift) * 2], 1),
                         torch.stack([k * torch.sin(a), k * torch.cos(a), r(-shift, shift) * 2], 1)], 1).to(dev)
    m = F.grid_sample(y, F.affine_grid(theta, y.shape, align_corners=False), align_corners=False, padding_mode="border")
    j = int(torch.randint(-morph, morph + 1, (1,), generator=g))
    if j:
        m = F.max_pool2d(m, 2 * abs(j) + 1, 1, abs(j)) if j > 0 else -F.max_pool2d(-m, 2 * abs(j) + 1, 1, abs(j))
    m = F.avg_pool2d(m, 5, 1, 2, count_include_pad=False)
    if real is not None:
        m = torch.where(has.to(dev)[:, None, None, None], real, m)
    keep = (torch.rand(n, generator=g) >= empty).to(dev)[:, None, None, None]
    return m * keep


def camera(x, g):
    """Webcam-like damage on a batch (N3HW in [-1, 1]), each effect on a random half of the samples: blur, channel gains, gamma,
    lower contrast, noise. The target stays the one made on the clean image (#353). The blur resizes by size, not scale_factor:
    scale_factor keeps the unrounded scale and shifts the image off its target."""
    n, dev = len(x), x.device
    r = lambda lo, hi, c=1: (torch.rand(n, c, 1, 1, generator=g) * (hi - lo) + lo).to(dev)
    on = lambda: r(0, 1) < 0.5
    v = (x + 1) / 2
    k = float(torch.rand(1, generator=g)) * 0.5 + 0.35
    small = F.interpolate(v, size=[round(d * k) for d in v.shape[-2:]], mode="bilinear", align_corners=False)
    v = torch.where(on(), F.interpolate(small, size=v.shape[-2:], mode="bilinear", align_corners=False), v)
    v = torch.where(on(), v * torch.exp(r(-0.2, 0.2, 3)), v).clamp(0, 1)
    v = torch.where(on(), v.clamp_min(1e-4) ** torch.exp(r(-0.7, 0.7)), v)
    c = r(0.45, 1)
    v = torch.where(on(), v * c + r(0, 1) * (1 - c), v)
    noise = torch.Generator(dev).manual_seed(int(torch.randint(2 ** 31, (1,), generator=g)))
    v = torch.where(on(), v + torch.randn(v.shape, generator=noise, device=dev) * r(0, 0.06), v)
    return v.clamp(0, 1) * 2 - 1


def build(args):
    if args.get("hand_branch"):
        return HandBranch(OUT / args["hand_branch"])
    seg = (args.get("size", 256), args.get("widen", 0.0), args.get("freeze_first", 0))
    assert not seg[1] or seg[2], "--widen keeps the frozen part's shapes, so it needs --freeze-first"
    if args.get("prev_mask"):
        return PrevMaskPerson(*seg)
    if args.get("init") == "selfie_segmenter":
        return SegmenterPerson(*seg)
    return MulticlassPerson() if args.get("init") == "multiclass" else Student(args["width"])


def batches(x, y, batch, device, shuffle, generator=None, w=None, prev=None):
    order = torch.randperm(len(x), generator=generator) if shuffle else torch.arange(len(x))
    for i in range(0, len(x), batch):
        idx = order[i:i + batch]
        xb, yb = (x[idx].to(device).float() / 127.5 - 1), (y[idx].to(device).float() / 255)
        pb = None if prev is None else (prev[0][idx].to(device).float() / 255, prev[1][idx])
        if prev is not None and len(prev) == 4:
            r = prev[3][idx]
            pb = pb + (r >= 0, prev[2][r[r >= 0]].to(device).float() / 127.5 - 1)
        yield xb, yb, None if w is None else w[idx].to(device).float(), pb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["hagrid:data/hagrid_v1/train_500.txt:9000"])
    ap.add_argument("--teacher", default="teacher", help="read teacher masks from .cache/train-data/<source>_<teacher>/")
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="constant",
                    help="cosine decays the learning rate from --lr to 0 over all training steps")
    ap.add_argument("--hard-targets", action="store_true",
                    help="cut the teacher probability at 0.5 into 0 or 1 after resizing, so the student does not learn a soft edge")
    ap.add_argument("--freeze-first", type=int, default=0, help="keep the first N parameter tensors (graph order) at their init")
    ap.add_argument("--widen", type=float, default=0.0,
                    help="with --init selfie_segmenter, widen the channel groups after --freeze-first by this factor, output "
                         "unchanged at the start (train/widen.py, #328)")
    ap.add_argument("--box-weight", type=float, default=1.0, help="multiply the loss inside the teacher's hand boxes by this")
    ap.add_argument("--ignore-region", action="store_true",
                    help="no loss where .cache/train-data/<source>_<teacher>_ignore/<stem>.png is set (samples without a file keep all pixels)")
    ap.add_argument("--flip", action="store_true", help="mirror a random half of each training batch left to right")
    ap.add_argument("--camera-aug", action="store_true",
                    help="show the student webcam-like damage (blur, colour cast, gamma, low contrast, noise); the target is the clean image's (#353)")
    ap.add_argument("--init", choices=["scratch", *TFLITE], default="scratch",
                    help="fine-tune that MediaPipe model (multiclass is selfie_multiclass_256x256 and takes --size 256; selfie_segmenter takes "
                         "any multiple of 16, see train/tflite_resize.py; "
                         "--width is ignored)")
    ap.add_argument("--hand-branch", default="",
                    help="train a branch of this finished run that finds hands (HandBranch); --teacher holds the hand boxes")
    ap.add_argument("--prev-mask", action="store_true",
                    help="selfie_segmenter that also takes the previous frame's mask (#273), trained on fake_prev of the target")
    ap.add_argument("--prev-empty", type=float, default=0.15, help="share of --prev-mask batches with an empty previous mask")
    ap.add_argument("--self-prev", action="store_true",
                    help="for samples with a <source>_prevframes image, the previous mask is the student's own output on that frame (#292)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="also write the run dir NAME_eK after every K-th epoch, so one run gives the whole epoch curve")
    ap.add_argument("--resume", default="",
                    help="continue the run dir that --save-every wrote (NAME_eK) from epoch K+1, with its optimizer, schedule and shuffle state; "
                         "pass the same arguments as the first call")
    ap.add_argument("--name", default="smoke")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    x, y = load_pairs(args.data, args.size, args.teacher)
    if args.hard_targets:
        y = (y >= 128).to(y.dtype) * 255
    split = torch.randperm(len(x), generator=torch.Generator().manual_seed(args.seed))
    xv, yv, xt, yt = x[split[:args.val]], y[split[:args.val]], x[split[args.val:]], y[split[args.val:]]
    wt = 1 + (args.box_weight - 1) * load_masks(args.data, args.size, args.teacher).float() if args.box_weight != 1 else None
    if args.ignore_region:
        keep = 1 - load_masks(args.data, args.size, args.teacher, "ignore").float()
        print(f"ignored pixel share: {1 - float(keep.mean()):.4f}", flush=True)
        wt = keep if wt is None else wt * keep
    wt = None if wt is None else wt[split[args.val:]].half()
    pv = pt = None
    if args.prev_mask:
        P, H = load_prevs(args.data, args.size, args.teacher)
        pv, pt = (P[split[:args.val]], H[split[:args.val]]), (P[split[args.val:]], H[split[args.val:]])
        if args.self_prev:
            I, rows = load_prev_frames(args.data, args.size)
            pt = pt + (I, rows[split[args.val:]])
            print(f"previous frames for --self-prev: {int((pt[3] >= 0).sum())}", flush=True)
        print(f"real previous masks: train {int(pt[1].sum())} val {int(pv[1].sum())}", flush=True)
    assert not args.prev_mask or args.init == "selfie_segmenter", "--prev-mask builds on selfie_segmenter"
    assert not args.widen or args.init == "selfie_segmenter", "--widen builds on selfie_segmenter"
    assert args.init in ("scratch", "selfie_segmenter") or args.size == 256, f"{args.init} takes 256x256 input"
    model = build(vars(args)).to(device)
    params = sum(p.numel() for p in model.parameters())
    for p in list(model.parameters())[:args.freeze_first]:
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    steps = args.epochs * -(-len(xt) // args.batch)
    decay = {"constant": lambda step: 1.0, "cosine": lambda step: 0.5 * (1 + math.cos(math.pi * step / steps))}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, decay[args.schedule])
    print(f"device {device} train {len(xt)} val {len(xv)} params {params} load {time.time() - t0:.1f}s", flush=True)

    def val_loss():
        model.eval()
        total, agree = 0.0, 0.0
        with torch.no_grad():
            vg = torch.Generator().manual_seed(1)
            for xb, yb, _, pb in batches(xv, yv, args.batch, device, False, prev=pv):
                logits = model(torch.cat([xb, fake_prev(yb, vg, real=pb[0], has=pb[1])], 1) if args.prev_mask else xb)
                yb = F.adaptive_avg_pool2d(yb, logits.shape[-2:])
                total += F.binary_cross_entropy_with_logits(logits, yb, reduction="mean").item() * len(xb)
                agree += ((logits > 0) == (yb >= 0.5)).float().mean().item() * len(xb)
        model.train()
        return total / len(xv), agree / len(xv)

    p = (yv.float() / 255).clamp(1e-6, 1 - 1e-6)
    floor = float(-(p * p.log() + (1 - p) * (1 - p).log()).mean())
    majority = float(max((yv >= 128).float().mean(), (yv < 128).float().mean()))
    history = [{"epoch": 0, "val_bce": val_loss()[0], "val_bce_floor": floor, "val_majority_agreement": majority}]
    print(f"epoch 0 val_bce {history[0]['val_bce']:.4f} floor {floor:.4f} majority_agree {majority:.4f}", flush=True)
    g = torch.Generator().manual_seed(args.seed)
    start = 1
    if args.resume:
        r = torch.load(Path(args.resume) / "resume.pt", map_location=device)
        model.load_state_dict(torch.load(Path(args.resume) / "student.pt", map_location=device))
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"])
        g.set_state(r["gen"].cpu())
        start = r["epoch"] + 1
        history = json.loads((Path(args.resume) / "history.json").read_text())["history"]
        print(f"resumed {args.resume} at epoch {start}", flush=True)
    for epoch in range(start, args.epochs + 1):
        t = time.time()
        losses = []
        for xb, yb, wb, pb in batches(xt, yt, args.batch, device, True, g, wt, pt):
            if args.flip:
                f = (torch.rand(len(xb), generator=g) < 0.5).to(device)[:, None, None, None]
                xb, yb = torch.where(f, xb.flip(-1), xb), torch.where(f, yb.flip(-1), yb)
                wb = None if wb is None else torch.where(f, wb.flip(-1), wb)
                if pb is not None:
                    q = (torch.where(f, pb[0].flip(-1), pb[0]), pb[1])
                    if len(pb) == 4:
                        fs = f[pb[2].to(device)]
                        q = q + (pb[2], torch.where(fs, pb[3].flip(-1), pb[3]))
                    pb = q
            if args.camera_aug:
                xb = camera(xb, g)
            if args.self_prev and pb is not None and len(pb) == 4 and len(pb[3]):
                # the student's own output on frame t-k, fed its teacher's previous mask, becomes frame t's previous mask
                sel = pb[2].to(device)
                with torch.no_grad():
                    own = torch.sigmoid(model(torch.cat([pb[3], fake_prev(pb[0][sel], g, empty=0.0)], 1)))
                real = pb[0].clone()
                real[sel] = own
                pb = (real, pb[2] | pb[1])
            if args.prev_mask:
                xb = torch.cat([xb, fake_prev(yb, g, args.prev_empty, real=pb[0], has=pb[1])], 1)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, F.adaptive_avg_pool2d(yb, logits.shape[-2:]), weight=wb)
            if wb is not None:
                loss = loss / wb.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        vb, va = val_loss()
        history.append({"epoch": epoch, "train_bce": float(np.mean(losses)), "val_bce": vb, "val_pixel_agreement": va, "seconds": time.time() - t})
        print(f"epoch {epoch} train_bce {np.mean(losses):.4f} val_bce {vb:.4f} val_agree {va:.4f} {time.time() - t:.1f}s", flush=True)
        if args.save_every and epoch % args.save_every == 0 and epoch < args.epochs:
            save(OUT / f"{args.name}_e{epoch}", model, args, device, params, history)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "gen": g.get_state(), "epoch": epoch},
                       OUT / f"{args.name}_e{epoch}" / "resume.pt")

    save(OUT / args.name, model, args, device, params, history)


def save(out, model, args, device, params, history):
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "student.pt")
    (out / "history.json").write_text(json.dumps({"args": vars(args), "device": str(device), "params": params, "history": history}, indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--gen"]:
        import gen
        gen.main(sys.argv[2:])
    else:
        main()
