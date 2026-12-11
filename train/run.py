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


def load_boxes(data, size, teacher):
    """1 inside the hand boxes of .cache/train-data/<source>_<teacher>_box/<stem>.png, 0 where a source has no box dir."""
    boxes = []
    for entry in data:
        source, list_file, *limit = entry.split(":")
        lines = (KIRINUKI / list_file).read_text().split()
        d = ORG / f".cache/train-data/{source}_{teacher}_box"
        for line in lines[:int(limit[0])] if limit else lines:
            b = np.asarray(Image.open(d / f"{Path(line).stem}.png").resize((size, size), Image.NEAREST)) >= 128 if d.exists() else np.zeros((size, size), bool)
            boxes.append(b)
    return torch.from_numpy(np.stack(boxes))[:, None].to(torch.uint8)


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
    train/tflite_resize.py does to the tflite, so the output is size x size."""

    def __init__(self, size=256):
        super().__init__()
        self.net = TFLiteModule(TFLITE["selfie_segmenter"])
        assert size % 16 == 0, f"selfie_segmenter takes a multiple of 16, not {size}"
        if size != 256:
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


def build(args):
    if args.get("init") == "selfie_segmenter":
        return SegmenterPerson(args.get("size", 256))
    return MulticlassPerson() if args.get("init") == "multiclass" else Student(args["width"])


def batches(x, y, batch, device, shuffle, generator=None, w=None):
    order = torch.randperm(len(x), generator=generator) if shuffle else torch.arange(len(x))
    for i in range(0, len(x), batch):
        idx = order[i:i + batch]
        xb, yb = (x[idx].to(device).float() / 127.5 - 1), (y[idx].to(device).float() / 255)
        yield xb, yb, None if w is None else w[idx].to(device)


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
    ap.add_argument("--box-weight", type=float, default=1.0, help="multiply the loss inside the teacher's hand boxes by this")
    ap.add_argument("--flip", action="store_true", help="mirror a random half of each training batch left to right")
    ap.add_argument("--shift-consistency", type=float, default=0.0,
                    help="add this times the squared difference between the probabilities of each batch and of the batch shifted by a "
                         "random 0..--shift-max pixels, compared after shifting back")
    ap.add_argument("--shift-max", type=int, default=15)
    ap.add_argument("--shift-skip-hands", action="store_true", help="leave the teacher's hand boxes out of the shift consistency")
    ap.add_argument("--init", choices=["scratch", *TFLITE], default="scratch",
                    help="fine-tune that MediaPipe model (multiclass is selfie_multiclass_256x256 and takes --size 256; selfie_segmenter takes "
                         "any multiple of 16, see train/tflite_resize.py; "
                         "--width is ignored)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="also write the run dir NAME_eK after every K-th epoch, so one run gives the whole epoch curve")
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
    wt = (1 + (args.box_weight - 1) * load_boxes(args.data, args.size, args.teacher).float())[split[args.val:]] if args.box_weight != 1 else None
    assert args.init in ("scratch", "selfie_segmenter") or args.size == 256, f"{args.init} takes 256x256 input"
    model = build(vars(args)).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = args.epochs * -(-len(xt) // args.batch)
    decay = {"constant": lambda step: 1.0, "cosine": lambda step: 0.5 * (1 + math.cos(math.pi * step / steps))}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, decay[args.schedule])
    print(f"device {device} train {len(xt)} val {len(xv)} params {params} load {time.time() - t0:.1f}s", flush=True)

    def val_loss():
        model.eval()
        total, agree = 0.0, 0.0
        with torch.no_grad():
            for xb, yb, _ in batches(xv, yv, args.batch, device, False):
                logits = model(xb)
                total += F.binary_cross_entropy_with_logits(logits, yb, reduction="sum").item()
                agree += ((logits > 0) == (yb >= 0.5)).float().sum().item()
        n = yv.numel()
        model.train()
        return total / n, agree / n

    p = (yv.float() / 255).clamp(1e-6, 1 - 1e-6)
    floor = float(-(p * p.log() + (1 - p) * (1 - p).log()).mean())
    majority = float(max((yv >= 128).float().mean(), (yv < 128).float().mean()))
    history = [{"epoch": 0, "val_bce": val_loss()[0], "val_bce_floor": floor, "val_majority_agreement": majority}]
    print(f"epoch 0 val_bce {history[0]['val_bce']:.4f} floor {floor:.4f} majority_agree {majority:.4f}", flush=True)
    g = torch.Generator().manual_seed(args.seed)
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        losses, cons_losses = [], []
        for xb, yb, wb in batches(xt, yt, args.batch, device, True, g, wt):
            if args.flip:
                f = (torch.rand(len(xb), generator=g) < 0.5).to(device)[:, None, None, None]
                xb, yb = torch.where(f, xb.flip(-1), xb), torch.where(f, yb.flip(-1), yb)
                wb = None if wb is None else torch.where(f, wb.flip(-1), wb)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, weight=wb)
            if wb is not None:
                loss = loss / wb.mean()
            if args.shift_consistency:
                cons = shift_consistency(model, xb, logits, args.shift_max, g, wb if args.shift_skip_hands else None)
                loss = loss + args.shift_consistency * cons
                cons_losses.append(cons.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        vb, va = val_loss()
        history.append({"epoch": epoch, "train_bce": float(np.mean(losses)), "val_bce": vb, "val_pixel_agreement": va, "seconds": time.time() - t,
                        **({"train_shift_mse": float(np.mean(cons_losses))} if cons_losses else {})})
        print(f"epoch {epoch} train_loss {np.mean(losses):.4f} val_bce {vb:.4f} val_agree {va:.4f} "
              f"{f'shift_mse {np.mean(cons_losses):.5f} ' if cons_losses else ''}{time.time() - t:.1f}s", flush=True)
        if args.save_every and epoch % args.save_every == 0 and epoch < args.epochs:
            save(OUT / f"{args.name}_e{epoch}", model, args, device, params, history)

    save(OUT / args.name, model, args, device, params, history)


def shift_consistency(model, xb, logits, smax, g, wb=None):
    """Mean squared difference of the probabilities where the batch and its copy shifted by (dy, dx) see the same pixels,
    outside the hand boxes (wb > 1) when wb is given."""
    dy, dx = (int(v) for v in torch.randint(0, smax + 1, (2,), generator=g))
    size = xb.shape[-1]
    shifted = F.pad(xb, (0, dx, 0, dy), mode="replicate")[..., dy:dy + size, dx:dx + size]
    p, q = torch.sigmoid(logits), torch.sigmoid(model(shifted))
    sq = (q[..., :size - dy, :size - dx] - p[..., dy:, dx:]) ** 2
    if wb is None:
        return sq.mean()
    keep = (wb[..., dy:, dx:] <= 1).float()
    return (sq * keep).sum() / keep.sum().clamp(min=1)


def save(out, model, args, device, params, history):
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "student.pt")
    (out / "history.json").write_text(json.dumps({"args": vars(args), "device": str(device), "params": params, "history": history}, indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
