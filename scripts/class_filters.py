"""Which deep filters drive one emotion's prediction (default Happy), and where on the face do they fire?

Usage: python scripts/class_filters.py [Happy|Sad|...] [CONTRAST]
  CONTRAST (e.g. Fear): the last two columns show two faces of that emotion, one the model gets right and one
  it mistakes for the target emotion (each picked at random within its group). Default: two other emotions.

Model: big_s0 (one of the two final FER2025 models), 112 px input as in training.
Layer: the last convolutional layer (conv_head + BN + SiLU: 1280 channels on a 4x4 grid), which feeds the
classifier directly: logit_c = b_c + sum_k W[c,k] * mean(A_k). So W[Happy,k] * mean(A_k) is channel k's exact
contribution to the Happy score.

Channel choice: the 3 channels with the largest Happy contribution on correctly classified Happy test photos
minus their contribution on all other test photos (strong AND specific to Happy).

Writes outputs/fig_<emotion>_filters.png (maps on 4 faces of that emotion + 2 others, one colour scale per filter),
outputs/fig_<emotion>_filter_selectivity.png (mean activation per true emotion), outputs/<emotion>_filters.csv.
"""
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
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from train import GPUBatcher  # noqa: E402

CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")
C = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
TARGET = C.index(sys.argv[1]) if len(sys.argv) > 1 else 3
NAME = C[TARGET]
CONTRAST = C.index(sys.argv[2]) if len(sys.argv) > 2 else None
OTHERS = ([(CONTRAST, CONTRAST), (CONTRAST, TARGET)] if CONTRAST is not None  # (true, predicted)
          else [(c, c) for c in {3: (5, 4), 5: (4, 3)}.get(TARGET, (3, 4))])
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def main():
    dev = best_device()
    m = make_7class_head(load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev))
    m.load_state_dict(torch.load(os.path.join(OUT, "runs", "big_s0", "best.pt"), map_location=dev))
    m.eval()
    X = np.load(os.path.join(CACHE, "test_base.npy"))
    meta = pd.read_csv(os.path.join(CACHE, "test_meta.csv"))
    y = meta.label.to_numpy()
    strict = np.load(os.path.join(CACHE, "test_strict_mask.npy"))
    b = GPUBatcher(dev, 112)

    feats, probs = [], []
    with torch.no_grad():
        for s in range(0, len(X), 256):
            f = m.forward_features(b(torch.from_numpy(X[s:s + 256]), augment=False))
            feats.append(f.float().cpu().numpy().astype(np.float16))
            probs.append(torch.softmax(m.classifier(f.mean((2, 3))), 1).float().cpu().numpy())
    A = np.concatenate(feats).astype(np.float32)  # (N, 1280, 4, 4)
    P = np.concatenate(probs)
    pred = P.argmax(1)
    W = m.classifier.weight[TARGET].detach().float().cpu().numpy()

    pooled = A.mean((2, 3))  # (N, 1280)
    contrib = pooled * W  # contribution to the target logit
    hap = (y == TARGET) & (pred == TARGET)
    score = contrib[hap].mean(0) - contrib[y != TARGET].mean(0)
    top = np.argsort(score)[::-1][:3]

    # where does each channel peak on happy photos? rows 0-1 = upper half (eyes), rows 2-3 = lower half (mouth)
    rows = []
    for k in top:
        peak_row = A[hap, k].reshape(hap.sum(), -1).argmax(1) // 4
        rows.append({"channel": int(k), "weight_to_target": W[k],
                     "contribution_target": contrib[hap, k].mean(), "contribution_other": contrib[y != TARGET, k].mean(),
                     "peak_in_lower_half_%": (peak_row >= 2).mean() * 100,
                     **{f"peak_row{r}_%": (peak_row == r).mean() * 100 for r in range(4)},
                     **{f"mean_act_{c}": pooled[y == i, k].mean() for i, c in enumerate(C)}})
    info = pd.DataFrame(rows)
    info.to_csv(os.path.join(OUT, f"{NAME.lower()}_filters.csv"), index=False)
    print(info.round(3).T.to_string())
    tot = contrib[hap].sum(1)
    print("share of the summed positive " + NAME + " evidence from these 3 channels: %.1f%%"
          % (100 * contrib[hap][:, top].clip(0).sum() / contrib[hap].clip(0).sum()))

    # examples: confident, correct, face fills the frame, no copy in training
    rng = np.random.default_rng(3)
    big = (meta.eye_dist >= 20).to_numpy() & strict
    ex_h = rng.choice(np.flatnonzero(hap & big & (P[:, TARGET] > 0.95)), 4, replace=False)
    ex_o = [rng.choice(np.flatnonzero((y == t) & (pred == p) & big & (P[:, p] > (0.9 if t == p else 0.5))))
            for t, p in OTHERS]
    ex = list(ex_h) + ex_o

    fig, ax = plt.subplots(4, len(ex), figsize=(1.75 * len(ex), 7.4))
    for j, i in enumerate(ex):
        g = X[i].astype(np.float32).mean(2)
        ax[0, j].imshow(X[i]); ax[0, j].set_title(f"true {C[y[i]]}, pred {C[pred[i]]}\nP({NAME}) {P[i, TARGET]:.2f}", fontsize=7.5)
        for r, k in enumerate(top):
            vmax = np.percentile(A[hap, k].max((1, 2)), 95)  # one scale per filter, shared by all faces
            amap = F.interpolate(torch.from_numpy(A[i, k][None, None]), size=(112, 112), mode="bicubic",
                                 align_corners=False)[0, 0].numpy().clip(0, None)
            ax[r + 1, j].imshow(g, cmap="gray")
            ax[r + 1, j].imshow(amap, cmap="inferno", alpha=0.6, vmin=0, vmax=vmax)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    for r, k in enumerate(top):
        ax[r + 1, 0].set_ylabel(f"filter {k}", fontsize=9)
    ax[0, 0].set_ylabel("input", fontsize=9)
    fig.suptitle("Final conv layer (4x4 grid, smoothed): the 3 filters that vote most for " + NAME + "\n"
                 "same colour scale per filter; last two columns: "
                 + (f"{C[CONTRAST]} faces (right, then mistaken for {NAME})" if CONTRAST is not None else "other emotions"), fontsize=9, x=0.02, ha="left")
    plt.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.4)
    plt.savefig(os.path.join(OUT, f"fig_{NAME.lower()}_filters" + (f"_vs_{C[CONTRAST].lower()}" if CONTRAST is not None else "") + ".png"), dpi=170)

    fig, ax = plt.subplots(1, 3, figsize=(9, 2.8), sharey=False)
    for r, k in enumerate(top):
        v = [pooled[y == i, k].mean() for i in range(7)]
        ax[r].bar(range(7), v, color=[COL[TARGET] if i == TARGET else "#c8c8c8" for i in range(7)], width=0.7)
        ax[r].set_xticks(range(7)); ax[r].set_xticklabels(C, rotation=45, ha="right", fontsize=8)
        ax[r].set_title(f"filter {k}", fontsize=9, loc="left")
        ax[r].spines[["top", "right"]].set_visible(False); ax[r].grid(axis="y", color="#e6e6e6")
        ax[r].set_axisbelow(True)
    ax[0].set_ylabel("mean activation\n(test photos)", fontsize=8)
    fig.suptitle("How strongly each filter fires, by true emotion (17,500 test photos)", fontsize=9, x=0.02, ha="left")
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    plt.savefig(os.path.join(OUT, f"fig_{NAME.lower()}_filter_selectivity.png"), dpi=170)


if __name__ == "__main__":
    main()
