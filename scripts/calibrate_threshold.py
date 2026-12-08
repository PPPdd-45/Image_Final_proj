"""Find the contrast threshold below which CLAHE should be applied (conditional CLAHE).

Contrast score: robust luminance spread (p98 - p2)/255 per image (fer.photo.contrast).

Label-free candidates (adapt to any dataset's own contrast distribution, from TRAIN only):
  tukey     Q1 - 1.5 IQR            (lower outlier fence)
  mad3      median - 3 * 1.4826 MAD (robust 3-sigma)
  p05       5th percentile
Validated candidate (uses labels, VALIDATION only; test never touched):
  crossover  pool clean val + a darkened copy of val, bin images by contrast score, and measure
             accuracy with vs without CLAHE per bin for the given models; the threshold is
             where the CLAHE gain (smoothed) last stays positive.
Also sweeps test-time conditional CLAHE over thresholds on clean and dark val.

Usage: python scripts/calibrate_threshold.py aug_s0 aug_s1   (run dirs under outputs/runs)
Writes outputs/threshold.json, outputs/threshold_sweep.csv, outputs/threshold_bins.csv, outputs/fig_threshold.png
"""
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from fer.photo import clahe, contrast  # noqa: E402
from precompute import DEGRADATIONS  # noqa: E402
from train import GPUBatcher, predict  # noqa: E402

CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")
THRS = np.round(np.arange(0.0, 0.81, 0.05), 2)


def label_free():
    c = np.load(os.path.join(CACHE, "train_contrast.npy"))
    q1, med, q3 = np.percentile(c, [25, 50, 75])
    mad = np.median(np.abs(c - med))
    return {"tukey": float(q1 - 1.5 * (q3 - q1)), "mad3": float(med - 3 * 1.4826 * mad),
            "p05": float(np.percentile(c, 5))}


def main():
    runs = sys.argv[1:]
    dev = best_device()
    y = pd.read_csv(os.path.join(CACHE, "val_meta.csv")).label.to_numpy()
    X = np.load(os.path.join(CACHE, "val_base.npy"))
    rng = np.random.default_rng(0)
    Xd = np.stack([DEGRADATIONS["dark"](x, rng) for x in X])
    sets = {"clean": (X, contrast(X)), "dark": (Xd, contrast(Xd))}

    correct = {}  # (run, set, clahe?) -> bool per image
    for run in runs:
        d = os.path.join(OUT, "runs", run)
        args = json.load(open(os.path.join(d, "metrics.json")))["args"]
        model = make_7class_head(load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev))
        model.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location=dev))
        b = GPUBatcher(dev, args["res"])
        for name, (A, _) in sets.items():
            Ac = np.stack([clahe(a) for a in A])
            for tag, arr in [(False, A), (True, Ac)]:
                correct[(run, name, tag)] = predict(model, torch.from_numpy(arr), b).argmax(1).numpy() == y
        print("scored", run, flush=True)

    def acc(name, thr):
        s = sets[name][1] < thr
        return np.mean([np.where(s, correct[(r, name, True)], correct[(r, name, False)]).mean() for r in runs])

    sweep = pd.DataFrame([{"thr": t, "frac_clean": (sets["clean"][1] < t).mean(), "frac_dark": (sets["dark"][1] < t).mean(),
                           "acc_clean": acc("clean", t), "acc_dark": acc("dark", t)} for t in THRS])
    sweep.to_csv(os.path.join(OUT, "threshold_sweep.csv"), index=False)

    # per-bin CLAHE gain on pooled clean + dark val
    score = np.concatenate([sets["clean"][1], sets["dark"][1]])
    gain = np.mean([np.concatenate([correct[(r, n, True)].astype(float) - correct[(r, n, False)] for n in sets])
                    for r in runs], 0)
    edges = np.arange(0, 1.0001, 0.05)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (score >= lo) & (score < hi)
        if m.sum() >= 30:
            g = gain[m]
            rows.append({"lo": lo, "hi": hi, "n": int(m.sum()), "gain": g.mean(), "se": g.std() / np.sqrt(m.sum())})
    bins = pd.DataFrame(rows)
    bins["gain_smooth"] = bins.gain.rolling(3, center=True, min_periods=1).mean()
    pos = bins.gain_smooth.to_numpy() > 0
    # highest bin edge such that every bin from the bottom up to it has positive smoothed gain
    k = np.argmin(pos) if not pos.all() else len(pos)
    crossover = float(bins.hi.iloc[k - 1]) if k > 0 else 0.0
    bins.to_csv(os.path.join(OUT, "threshold_bins.csv"), index=False)

    th = {**label_free(), "crossover": crossover}
    th["frac_train_below"] = {k: float((np.load(os.path.join(CACHE, "train_contrast.npy")) < v).mean())
                             for k, v in th.items() if isinstance(v, float)}
    th["val_acc"] = {k: {"clean": acc("clean", v), "dark": acc("dark", v)}
                     for k, v in th.items() if isinstance(v, float)}
    th["val_acc"]["none"] = {"clean": acc("clean", 0), "dark": acc("dark", 0)}
    th["runs"] = runs
    json.dump(th, open(os.path.join(OUT, "threshold.json"), "w"), indent=1)
    print(sweep.round(4).to_string(index=False))
    print(bins.round(4).to_string(index=False))
    print(json.dumps(th, indent=1))

    # figure: left = CLAHE gain by contrast bin; right = contrast distributions
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4))
    mid = (bins.lo + bins.hi) / 2
    ax[0].axhline(0, color=INK2, lw=0.8)
    ax[0].errorbar(mid, bins.gain * 100, yerr=1.96 * bins.se * 100, fmt="o", color="#257de0", ms=5, capsize=2)
    ax[0].plot(mid, bins.gain_smooth * 100, color="#257de0", lw=2)
    ax[0].set_xlabel("contrast score (p98 − p2 luminance spread)")
    ax[0].set_ylabel("accuracy change from CLAHE (points)")
    ax[0].set_title("Where CLAHE helps (val, clean + darkened)", loc="left", color=INK)
    for name, ls in [("tukey", "--"), ("crossover", ":")]:
        for a in ax:
            a.axvline(th[name], color=INK, ls=ls, lw=1)
        ax[0].annotate(f"{name} {th[name]:.2f}", (th[name], ax[0].get_ylim()[1]), xytext=(3, -10),
                       textcoords="offset points", fontsize=8, color=INK)
    ax[0].grid(axis="y", color=GRID, lw=0.8)
    for name, col in [("clean", "#257de0"), ("dark", "#f47230")]:
        ax[1].hist(sets[name][1], bins=40, range=(0, 1), color=col, alpha=0.7, label=f"val {name}")
    ax[1].set_xlabel("contrast score"); ax[1].set_ylabel("images")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("Contrast score distribution", loc="left", color=INK)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_threshold.png"), dpi=150)


if __name__ == "__main__":
    main()
