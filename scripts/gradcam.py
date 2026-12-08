"""Where do the fine-tuned models look? Grad-CAM concentration on facial features.

Usage: python scripts/gradcam.py [--seed 0] [--n 2000]
For every pipeline's fine-tuned model, compute Grad-CAM (last conv block, true class) on
the same test images with a usable face, and measure
   feature_mass  = share of CAM mass inside the eye/brow + mouth boxes
   concentration = feature_mass / share of canvas area those boxes cover  (1 = no preference)
-> outputs/gradcam.csv, outputs/fig_gradcam.png
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from analyze_preprocessing import canvas_landmarks, feature_mask  # noqa: E402
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from fer.preprocess import PIPELINES  # noqa: E402
from train import GPUBatcher  # noqa: E402

CACHE = os.path.join(ROOT, "data", "cache")
OUT = os.path.join(ROOT, "outputs")


def cams(model, X, y, batcher, bs=64):
    feats = {}
    h = model.bn2.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    out = []
    model.eval()
    for s in range(0, len(X), bs):
        x = batcher(X[s:s + bs], augment=False)
        logits = model(x)
        a = feats["a"]
        g = torch.autograd.grad(logits.gather(1, y[s:s + bs].to(x.device)[:, None]).sum(), a)[0]
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(112, 112), mode="bilinear", align_corners=False)[:, 0]
        out.append(cam.detach().cpu())
    h.remove()
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    dev = best_device()
    meta = pd.read_csv(os.path.join(CACHE, "test_meta.csv"))
    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(np.flatnonzero(meta.align_ok.to_numpy()), a.n, replace=False))
    y = torch.from_numpy(meta.label.to_numpy()[sel])
    rows, show = [], {}
    for p, stages in PIPELINES.items():
        ck = os.path.join(OUT, "runs", f"{p}_s{a.seed}", "best.pt")
        if not os.path.exists(ck):
            continue
        model = make_7class_head(load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev))
        model.load_state_dict(torch.load(ck, map_location=dev))
        X = torch.from_numpy(np.load(os.path.join(CACHE, f"test_{p}.npy"), mmap_mode="r")[sel])
        C = cams(model, X, y, GPUBatcher(dev, 112))
        lm = canvas_landmarks(meta.iloc[sel], "align" in stages)
        mass, area = [], []
        for c, l in zip(C, lm):
            m = feature_mask(l)
            if c.sum() <= 0 or m.sum() < 20:
                continue
            mass.append(c[m].sum() / c.sum()); area.append(m.mean())
        rows.append({"pipeline": p, "seed": a.seed, "n": len(mass), "feature_mass": float(np.mean(mass)),
                     "feature_area": float(np.mean(area)),
                     "concentration": float(np.mean(mass) / np.mean(area))})
        print(rows[-1], flush=True)
        show[p] = (X[:6].numpy(), C[:6])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "gradcam.csv"), index=False)

    pipes = list(show)
    fig, ax = plt.subplots(6, len(pipes), figsize=(1.7 * len(pipes), 1.7 * 6))
    for c, p in enumerate(pipes):
        X, C = show[p]
        for r in range(6):
            img = X[r] if X[r].ndim == 3 else np.repeat(X[r][..., None], 3, 2)
            ax[r, c].imshow(img); ax[r, c].imshow(C[r], cmap="magma", alpha=0.45)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(p, fontsize=9)
    fig.suptitle("Grad-CAM for the true class (same test images)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_gradcam.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
