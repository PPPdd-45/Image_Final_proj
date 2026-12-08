"""Evaluate base / aug / aug_cond runs with and without test-time conditional CLAHE.

For every run and every test condition (full 17.5k test set; 7k testsub clean/dark/blur/noisy_jpeg),
predict with: no conditioning, and conditional CLAHE at each threshold in outputs/threshold.json.
Paired bootstrap of accuracy difference vs base (no conditioning), matched by seed.

Usage: python scripts/evaluate_aug.py base aug aug_cond
Writes outputs/aug_eval.csv, outputs/aug_results.md, outputs/fig_aug.png
"""
import glob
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
from fer.photo import condition  # noqa: E402
from train import GPUBatcher, predict  # noqa: E402

CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")
SETS = {"test": "test", "clean": "testsub", "dark": "testsub-dark", "blur": "testsub-blur",
        "noisy_jpeg": "testsub-noisy_jpeg"}


def boot(ca, cb, n=2000, seed=0):
    d = cb - ca
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    return d.mean(), *np.percentile(d[idx].mean(1), [2.5, 97.5])


def main():
    names = sys.argv[1:]
    th = json.load(open(os.path.join(OUT, "threshold.json")))
    thrs = {"none": None, "tukey": th["tukey"], "crossover": th["crossover"]}
    dev = best_device()
    data = {}
    for k, tag in SETS.items():
        X = np.load(os.path.join(CACHE, f"{tag}_base.npy"))
        s = np.load(os.path.join(CACHE, f"{tag}_contrast.npy"))
        y = pd.read_csv(os.path.join(CACHE, f"{tag}_meta.csv")).label.to_numpy()
        data[k] = (y, {t: (X if v is None else condition(X, s, v)) for t, v in thrs.items()},
                   {t: 0.0 if v is None else float((s < v).mean()) for t, v in thrs.items()})

    correct, rows = {}, []
    for name in names:
        for d in sorted(glob.glob(os.path.join(OUT, "runs", f"{name}_s*"))):
            m = json.load(open(os.path.join(d, "metrics.json")))
            seed, res = m["seed"], m["args"]["res"]
            model = make_7class_head(load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev))
            model.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location=dev))
            b = GPUBatcher(dev, res)
            for k, (y, Xs, frac) in data.items():
                for t, X in Xs.items():
                    c = predict(model, torch.from_numpy(X), b).argmax(1).numpy() == y
                    correct[(name, seed, k, t)] = c
                    rows.append({"run": name, "seed": seed, "set": k, "test_cond": t, "frac_clahe": frac[t],
                                 "acc": c.mean()})
            print("done", d, flush=True)
    ev = pd.DataFrame(rows)

    # paired comparison vs base / none, averaged over matched seeds
    comp = []
    for (name, k, t), g in ev.groupby(["run", "set", "test_cond"]):
        seeds = [s for s in g.seed if ("base", s, k, "none") in correct]
        ca = np.mean([correct[("base", s, k, "none")] for s in seeds], 0)
        cb = np.mean([correct[(name, s, k, t)] for s in seeds], 0)
        dmean, lo, hi = boot(ca, cb)
        comp.append({"run": name, "test_cond": t, "set": k, "acc": g.acc.mean(), "frac_clahe": g.frac_clahe.iloc[0],
                     "d_vs_base": dmean, "ci_lo": lo, "ci_hi": hi, "seeds": len(g)})
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(OUT, "aug_eval.csv"), index=False)

    order = [(n, t) for n in names for t in thrs]
    md = [f"Thresholds: tukey={th['tukey']:.3f}, crossover={th['crossover']:.3f} (contrast score p98-p2)\n"]
    acc = comp.pivot_table(index=["run", "test_cond"], columns="set", values="acc").reindex(order)[list(SETS)]
    md += ["## Accuracy (mean over seeds)\n", acc.round(4).to_markdown(), ""]
    dd = comp.assign(s=lambda d: (d.d_vs_base * 100).round(2).astype(str) + " [" + (d.ci_lo * 100).round(1).astype(str)
                     + ", " + (d.ci_hi * 100).round(1).astype(str) + "]")
    md += ["## Difference vs base, no conditioning (points, 95% paired bootstrap CI)\n",
           dd.pivot_table(index=["run", "test_cond"], columns="set", values="s", aggfunc="first")
           .reindex(order)[list(SETS)].to_markdown(), ""]
    md += ["## Share of images that get CLAHE\n",
           comp.pivot_table(index="test_cond", columns="set", values="frac_clahe").reindex(list(thrs))[list(SETS)]
           .round(4).to_markdown(), ""]
    open(os.path.join(OUT, "aug_results.md"), "w").write("\n".join(md))
    print("\n".join(md))

    # figure: accuracy change vs base per condition for the main configurations
    show = [("aug", "none"), ("aug", "crossover"), ("aug_cond", "crossover"), ("base", "crossover")]
    show = [s for s in show if s in order]
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.8 / len(show)
    for i, (n, t) in enumerate(show):
        g = comp[(comp.run == n) & (comp.test_cond == t)].set_index("set").reindex(list(SETS))
        x = np.arange(len(SETS)) + i * w - 0.4 + w / 2
        ax.bar(x, g.d_vs_base * 100, width=w - 0.03, color=cols[i],
               label=f"{n}" + ("" if t == "none" else f" + cond. CLAHE ({t})"))
        ax.errorbar(x, g.d_vs_base * 100, yerr=[(g.d_vs_base - g.ci_lo) * 100, (g.ci_hi - g.d_vs_base) * 100],
                    fmt="none", color="#191919", lw=0.8, capsize=2)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(range(len(SETS)))
    ax.set_xticklabels(["full test\n(17.5k)", "clean", "dark", "blur", "noisy JPEG"])
    ax.set_ylabel("accuracy vs base (points)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_aug.png"), dpi=150)


if __name__ == "__main__":
    main()
