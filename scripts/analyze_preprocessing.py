"""Model-free measurements of what each pipeline does to the test images.

Usage: python scripts/analyze_preprocessing.py   -> outputs/quality.csv, outputs/fig_examples.png,
                                                   outputs/fig_mean_faces.png
Measured on test images where a usable face was found (align_ok), so every pipeline
is compared on the same images:
  eye_pos_std_px      spread of the eye-centre position across images (canvas px)
  mouth_pos_std_px    same for the mouth centre
  brightness_std      spread of per-image mean intensity across images (0-255)
  contrast_std        spread of per-image RMS contrast across images
  feature_contrast    mean local RMS contrast in the eye/brow and mouth boxes
  feature_sharpness   mean |Laplacian| in those boxes
  feature_vs_rest     feature_sharpness / sharpness of the rest of the canvas
"""
import os
import sys

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fer.constants import FER_CLASSES  # noqa: E402
from fer.preprocess import CANVAS, PIPELINES, TEMPLATE  # noqa: E402

CACHE = os.path.join(ROOT, "data", "cache")
OUT = os.path.join(ROOT, "outputs")
PTS = ["reye", "leye", "nose", "mouthr", "mouthl"]


def canvas_landmarks(meta, aligned):
    """Landmarks in each pipeline's 112x112 canvas: the template if aligned, else rescaled."""
    if aligned:
        return np.broadcast_to(TEMPLATE, (len(meta), 5, 2)).copy()
    xy = np.stack([meta[[f"{p}_x", f"{p}_y"]].to_numpy() for p in PTS], 1)
    sx, sy = CANVAS / meta.src_w.to_numpy(), CANVAS / meta.src_h.to_numpy()
    return xy * np.stack([sx, sy], 1)[:, None, :]


def feature_mask(lm):
    """Eye+brow boxes and a mouth box, sized by the eye distance."""
    m = np.zeros((CANVAS, CANVAS), bool)
    ed = np.linalg.norm(lm[0] - lm[1])
    for e in lm[:2]:
        x0, x1 = e[0] - 0.35 * ed, e[0] + 0.35 * ed
        y0, y1 = e[1] - 0.45 * ed, e[1] + 0.2 * ed      # include the brow
        m[max(int(y0), 0):max(int(y1), 0), max(int(x0), 0):max(int(x1), 0)] = True
    mc, mw = lm[3:].mean(0), abs(lm[4, 0] - lm[3, 0])
    x0, x1 = mc[0] - 0.5 * mw - 0.15 * ed, mc[0] + 0.5 * mw + 0.15 * ed
    y0, y1 = mc[1] - 0.3 * ed, mc[1] + 0.3 * ed
    m[max(int(y0), 0):max(int(y1), 0), max(int(x0), 0):max(int(x1), 0)] = True
    return m


def main():
    meta = pd.read_csv(os.path.join(CACHE, "test_meta.csv"))
    ok = meta.align_ok.to_numpy()
    sel = np.flatnonzero(ok)
    rows, means = [], {}
    for p, stages in PIPELINES.items():
        X = np.load(os.path.join(CACHE, f"test_{p}.npy"), mmap_mode="r")
        G = X[sel] if X.ndim == 3 else np.asarray([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in X[sel]])
        G = G.astype(np.float32)
        lm = canvas_landmarks(meta.iloc[sel], "align" in stages)
        eye_c, mouth_c = lm[:, :2].mean(1), lm[:, 3:].mean(1)
        fc, fs, rs = [], [], []
        for g, l in zip(G, lm):
            msk = feature_mask(l)
            lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
            if msk.sum() < 20:
                continue
            fc.append(g[msk].std()); fs.append(lap[msk].mean()); rs.append(lap[~msk].mean())
        rows.append({
            "pipeline": p,
            "eye_pos_std_px": float(np.sqrt(eye_c.var(0).sum())),
            "mouth_pos_std_px": float(np.sqrt(mouth_c.var(0).sum())),
            "brightness_std": float(G.mean((1, 2)).std()),
            "contrast_std": float(G.std((1, 2)).std()),
            "feature_contrast": float(np.mean(fc)),
            "feature_sharpness": float(np.mean(fs)),
            "feature_vs_rest": float(np.mean(fs) / np.mean(rs)),
        })
        means[p] = G.mean(0)
        print(rows[-1], flush=True)
    q = pd.DataFrame(rows)
    q.to_csv(os.path.join(OUT, "quality.csv"), index=False)

    # mean faces
    fig, ax = plt.subplots(1, len(means), figsize=(2.1 * len(means), 2.5))
    for a, (p, m) in zip(ax, means.items()):
        a.imshow(m, cmap="gray", vmin=0, vmax=255); a.set_title(p, fontsize=10); a.axis("off")
    fig.suptitle(f"Mean of {len(sel):,} test images per pipeline (sharper = features at the same pixels)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_mean_faces.png"), dpi=130); plt.close(fig)

    # examples: 7 test images (one per class, a usable face) x pipelines
    rng = np.random.default_rng(3)
    ex = [rng.choice(np.flatnonzero(ok & (meta.label.to_numpy() == c) & (meta.eye_dist.to_numpy() >= 20)))
          for c in range(7)]
    arrs = {p: np.load(os.path.join(CACHE, f"test_{p}.npy"), mmap_mode="r") for p in PIPELINES}
    fig, ax = plt.subplots(len(ex), len(PIPELINES), figsize=(1.6 * len(PIPELINES), 1.6 * len(ex)))
    for r, i in enumerate(ex):
        for c, p in enumerate(PIPELINES):
            img = arrs[p][i]
            ax[r, c].imshow(img if img.ndim == 3 else img, cmap=None if img.ndim == 3 else "gray", vmin=0, vmax=255)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(p, fontsize=9)
            if c == 0:
                ax[r, c].set_ylabel(FER_CLASSES[meta.label[i]], fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_examples.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
