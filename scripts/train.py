"""Fine-tune HSEmotion enet_b0 on one cached preprocessing pipeline.

Usage: python scripts/train.py --pipeline full --seed 0 [--epochs 6] [--res 112]
       python scripts/train.py --pipeline base --aug --cond-thr 0.29 --name aug_cond --seed 0
Identical recipe for every pipeline; only the input arrays differ.
--aug       random classical filters (CLAHE / denoise+sharpen / grayscale) on training images only
--cond-thr  conditional CLAHE: images with contrast score < thr get CLAHE in train, val AND test
--val-split / --test-split / --init   other datasets (e.g. RAVDESS: rav_val, rav_test) and warm starts
Writes outputs/runs/<name or pipeline>_s<seed>/{history.csv, metrics.json, test_logits.npy, best.pt}
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fer.constants import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from fer.photo import FilterAug, condition  # noqa: E402

CACHE = os.path.join(ROOT, "data", "cache")


def load_split(split, pipeline, cond_thr=None, mmap=False):
    x = np.load(os.path.join(CACHE, f"{split}_{pipeline}.npy"), mmap_mode="r" if mmap else None)
    low = np.zeros(len(x), bool)
    if cond_thr is not None:
        score = np.load(os.path.join(CACHE, f"{split}_contrast.npy"))
        low = score < cond_thr
        x = condition(x, score, cond_thr)
    y = torch.from_numpy(pd.read_csv(os.path.join(CACHE, f"{split}_meta.csv")).label.to_numpy())
    return (x if mmap else torch.from_numpy(x)), y, low  # memmap stays numpy (read on demand)


class GPUBatcher:
    """uint8 HxW(x3) on CPU -> normalised float NCHW on device, with optional augmentation."""

    def __init__(self, dev, res):
        self.dev, self.res = dev, res
        self.mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)

    def __call__(self, xb, augment, gen=None):
        x = xb.to(self.dev, non_blocking=True).float().div_(255)
        x = x.unsqueeze(1).expand(-1, 3, -1, -1) if x.dim() == 3 else x.permute(0, 3, 1, 2)
        n = x.shape[0]
        if augment:
            # geometry: flip, rotation +-10 deg, scale 0.9-1.1, shift +-6%
            r = lambda lo, hi: torch.rand(n, generator=gen) * (hi - lo) + lo  # noqa: E731
            ang, sc = r(-10, 10) * math.pi / 180, r(0.9, 1.1)
            flip = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
            cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
            theta = torch.stack([torch.stack([cos * flip, -sin, r(-.06, .06)], 1),
                                 torch.stack([sin * flip, cos, r(-.06, .06)], 1)], 1).to(self.dev)
            grid = F.affine_grid(theta, (n, 1, self.res, self.res), align_corners=False)
            # torch 2.3 MPS bug: grid_sample returns channel 0 copied into every channel.
            # Warp each channel as its own 1-channel image (channels folded into the batch).
            h, w = x.shape[-2:]
            x = F.grid_sample(x.reshape(n * 3, 1, h, w).contiguous(), grid.repeat_interleave(3, 0),
                              mode="bilinear", padding_mode="reflection", align_corners=False)
            x = x.reshape(n, 3, self.res, self.res)
            # photometry: brightness / contrast +-20% (same for every pipeline)
            b = r(-0.2, 0.2).to(self.dev).view(n, 1, 1, 1)
            c = r(0.8, 1.2).to(self.dev).view(n, 1, 1, 1)
            m = x.mean((1, 2, 3), keepdim=True)
            x = ((x - m) * c + m + b).clamp_(0, 1)
        elif x.shape[-1] != self.res:
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False,
                              antialias=x.shape[-1] > self.res)  # antialias only when shrinking (not on MPS)
        return ((x - self.mean) / self.std).contiguous()


@torch.no_grad()
def predict(model, X, batcher, bs=256):
    model.eval()
    out = []
    for s in range(0, len(X), bs):
        out.append(model(batcher(X[s:s + bs], augment=False)).float().cpu())
    return torch.cat(out)


def scores(logits, y):
    p = logits.argmax(1).numpy()
    return {"acc": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--res", type=int, default=112)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--aug", action="store_true", help="random classical-filter augmentation")
    ap.add_argument("--cond-thr", type=float, default=None, help="conditional CLAHE threshold")
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-aug", action="store_true", help="disable all augmentation (flip/rotate/scale/shift/brightness)")
    ap.add_argument("--train-split", default="train", help="cache name of the training split, e.g. trainbig")
    ap.add_argument("--subset", default=None, help=".npy of training indices to use (default: all)")
    ap.add_argument("--oof", default=None, help=".npy of training indices to predict after training -> oof_probs.npy")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--val-split", default="val", help="cache name of the validation split, e.g. rav_val")
    ap.add_argument("--test-split", default="test", help="cache name of the test split, e.g. rav_test")
    ap.add_argument("--init", default=None, help="start from this fine-tuned 7-class state dict (best.pt)")
    a = ap.parse_args()
    a.name = a.name or a.pipeline
    if (a.aug or a.cond_thr is not None) and a.pipeline != "base":
        ap.error("--aug / --cond-thr operate on colour base arrays")

    run_dir = os.path.join(ROOT, "outputs", "runs", f"{a.name}_s{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    dev = best_device()

    big = a.train_split != "train"
    Xtr, ytr, low_tr = load_split(a.train_split, a.pipeline, a.cond_thr, mmap=big)
    sub = torch.from_numpy(np.load(a.subset)) if a.subset else torch.arange(len(Xtr))
    print(f"training on {len(sub)} of {len(Xtr)} images from {a.train_split}", flush=True)
    Xva, yva, _ = load_split(a.val_split, a.pipeline, a.cond_thr)
    Xte, yte, _ = load_split(a.test_split, a.pipeline, a.cond_thr)
    faug = FilterAug(seed=a.seed) if a.aug else None
    if a.cond_thr is not None:
        print(f"conditional CLAHE: {low_tr.mean():.2%} of train images below {a.cond_thr}", flush=True)
    batcher = GPUBatcher(dev, a.res)

    model = make_7class_head(load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev))
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
        print("initialised from", a.init, flush=True)
    head = list(model.classifier.parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr},
                             {"params": head, "lr": a.lr * 3}], weight_decay=a.wd)
    steps_per_epoch = len(sub) // a.bs
    total, warm = a.epochs * steps_per_epoch, steps_per_epoch // 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

    hist, best_f1 = [], -1
    for ep in range(a.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        perm = sub[torch.randperm(len(sub), generator=gen)]
        for s in range(steps_per_epoch):
            idx = perm[s * a.bs:(s + 1) * a.bs]
            xb = torch.from_numpy(Xtr[np.sort(idx.numpy())]) if big else Xtr[idx]
            if big:  # sorted reads from the memmap; reorder labels to match
                idx = torch.from_numpy(np.sort(idx.numpy()))
            if faug is not None:  # already-conditioned images skip a second CLAHE
                xb = torch.from_numpy(faug(xb.numpy(), skip_clahe=low_tr[idx.numpy()]))
            x, y = batcher(xb, augment=not a.no_aug, gen=gen), ytr[idx].to(dev)
            loss = F.cross_entropy(model(x), y, label_smoothing=a.smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item() if s % 20 == 0 else 0; nb += s % 20 == 0
        va = scores(predict(model, Xva, batcher), yva.numpy())
        row = {"epoch": ep + 1, "train_loss": tot / max(nb, 1), "val_acc": va["acc"], "val_f1": va["macro_f1"],
               "sec": time.time() - t0}
        hist.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if va["macro_f1"] > best_f1:
            best_f1 = va["macro_f1"]
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
    pd.DataFrame(hist).to_csv(os.path.join(run_dir, "history.csv"), index=False)

    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=dev))
    if a.oof:
        oi = np.load(a.oof)
        probs = [torch.softmax(predict(model, torch.from_numpy(Xtr[oi[s:s + 4096]]), batcher), 1)
                 for s in range(0, len(oi), 4096)]
        np.save(os.path.join(run_dir, "oof_probs.npy"), torch.cat(probs).numpy())
        np.save(os.path.join(run_dir, "oof_idx.npy"), oi)
    if a.skip_test:
        print("TEST skipped", flush=True)
        return
    lt = predict(model, Xte, batcher)
    np.save(os.path.join(run_dir, "test_logits.npy"), lt.numpy())
    te = scores(lt, yte.numpy())
    res = {"pipeline": a.name, "input": a.pipeline, "seed": a.seed, "best_val_f1": best_f1, "test_acc": te["acc"],
           "test_macro_f1": te["macro_f1"], "args": vars(a)}
    json.dump(res, open(os.path.join(run_dir, "metrics.json"), "w"), indent=1)
    print("TEST", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
