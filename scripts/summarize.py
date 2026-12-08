"""Aggregate experiment outputs into tables (outputs/results.md) and figures.

Usage: python scripts/summarize.py
"""
import glob
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate import subsets  # noqa: E402
from fer.constants import FER_CLASSES  # noqa: E402
from fer.preprocess import PIPELINES  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
CACHE = os.path.join(ROOT, "data", "cache")
ORDER = list(PIPELINES)
# categorical slots 1-6 of the validated reference palette, fixed order = pipeline order
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def load_runs():
    meta = pd.read_csv(os.path.join(CACHE, "test_meta.csv"))
    y = meta.label.to_numpy()
    runs = {}
    for f in glob.glob(os.path.join(OUT, "runs", "*", "metrics.json")):
        m = json.load(open(f))
        d = os.path.dirname(f)
        runs[(m["pipeline"], m["seed"])] = {
            "pred": np.load(os.path.join(d, "test_logits.npy")).argmax(1),
            "hist": pd.read_csv(os.path.join(d, "history.csv")), **m}
    return meta, y, runs


def paired_bootstrap(y, preds_a, preds_b, n=2000, seed=0):
    """Accuracy / macro-F1 difference (b - a), averaged over matched seeds, with 95% CI
    from resampling test images (same resample for every seed)."""
    rng = np.random.default_rng(seed)
    ca = np.mean([p == y for p in preds_a], 0)
    cb = np.mean([p == y for p in preds_b], 0)
    diff = cb - ca
    idx = rng.integers(0, len(y), (n, len(y)))
    boots = diff[idx].mean(1)
    f1d = np.mean([f1_score(y, b, average="macro") - f1_score(y, a, average="macro")
                   for a, b in zip(preds_a, preds_b)])
    return diff.mean(), np.percentile(boots, [2.5, 97.5]), f1d


def main():
    meta, y, runs = load_runs()
    seeds = sorted({s for _, s in runs})
    md = []

    # 1. zero-shot
    zs = os.path.join(OUT, "zeroshot.csv")
    if os.path.exists(zs):
        z = pd.read_csv(zs)
        t = z.pivot(index="pipeline", columns="subset", values="acc").reindex(ORDER)
        md += ["## Zero-shot (pretrained, 224 px, no fine-tuning): accuracy\n",
               t[["all", "face_crop", "small_face_or_none", "jpeg", "png"]].round(4).to_markdown(), ""]

    # 2. fine-tuned main table
    rows = []
    for p in ORDER:
        have = [s for s in seeds if (p, s) in runs]
        if not have:
            continue
        acc = [runs[(p, s)]["test_acc"] for s in have]
        f1 = [runs[(p, s)]["test_macro_f1"] for s in have]
        r = {"pipeline": p, "seeds": len(have), "test_acc": np.mean(acc), "acc_range": np.ptp(acc),
             "test_macro_f1": np.mean(f1)}
        common = [s for s in have if ("base", s) in runs]
        if p != "base" and common:
            d, ci, f1d = paired_bootstrap(y, [runs[("base", s)]["pred"] for s in common],
                                          [runs[(p, s)]["pred"] for s in common])
            r.update({"d_acc_vs_base": d, "ci95_lo": ci[0], "ci95_hi": ci[1], "d_f1_vs_base": f1d})
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "results.csv"), index=False)
    md += ["## Fine-tuned (112 px, 6 epochs, identical recipe): test set, 17,500 images\n",
           res.round(4).to_markdown(index=False), ""]

    # 3. subsets and per-class, averaged over seeds
    sub_rows, cls_rows = [], []
    for p in ORDER:
        have = [s for s in seeds if (p, s) in runs]
        if not have:
            continue
        for name, m in subsets(meta).items():
            sub_rows.append({"pipeline": p, "subset": name,
                             "acc": np.mean([(runs[(p, s)]["pred"][m] == y[m]).mean() for s in have])})
        f = np.mean([f1_score(y, runs[(p, s)]["pred"], average=None) for s in have], 0)
        cls_rows.append({"pipeline": p, **dict(zip(FER_CLASSES, f))})
    sub = pd.DataFrame(sub_rows).pivot(index="pipeline", columns="subset", values="acc").reindex(ORDER).dropna(how="all")
    n_sub = {k: int(v.sum()) for k, v in subsets(meta).items()}
    sub.columns = [f"{c} (n={n_sub[c]})" for c in sub.columns]
    md += ["## Fine-tuned accuracy by kind of test image\n", sub.round(4).to_markdown(), ""]
    cls = pd.DataFrame(cls_rows).set_index("pipeline")
    md += ["## Fine-tuned per-class F1\n", cls.round(3).to_markdown(), ""]

    # 4. learning curves
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for p in ORDER:
        hs = [runs[(p, s)]["hist"] for s in seeds if (p, s) in runs]
        if not hs:
            continue
        v = np.mean([h.val_f1.to_numpy() for h in hs], 0)
        ep = hs[0].epoch.to_numpy()
        ax.plot(ep, v, color=COLORS[p], lw=2, marker="o", ms=4, label=p)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation macro-F1")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Learning curves (mean over seeds)", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_learning_curves.png"), dpi=150); plt.close(fig)

    # 5. test result chart: macro-F1 per pipeline, seeds as dots
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for i, p in enumerate(res.pipeline):
        f1s = [runs[(p, s)]["test_macro_f1"] for s in seeds if (p, s) in runs]
        ax.barh(i, np.mean(f1s), color="#84b9f3", height=0.6)
        ax.scatter(f1s, [i] * len(f1s), color="#0f4a96", s=14, zorder=3)
        ax.annotate(f"{np.mean(f1s):.3f}", (np.mean(f1s), i), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    lo = res.test_macro_f1.min() - 0.03
    ax.set_xlim(lo, res.test_macro_f1.max() + 0.02)
    ax.set_yticks(range(len(res))); ax.set_yticklabels(res.pipeline); ax.invert_yaxis()
    ax.set_xlabel("test macro-F1 (bar = mean, dots = seeds; axis does not start at 0)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_results.png"), dpi=150); plt.close(fig)

    # 6. robustness
    rb = os.path.join(OUT, "robustness.csv")
    if os.path.exists(rb):
        r = pd.read_csv(rb)
        r = r[r.subset == "all"].groupby(["pipeline", "condition"]).acc.mean().unstack()
        conds = [c for c in ["clean", "dark", "blur", "noisy_jpeg"] if c in r.columns]
        r = r.reindex(ORDER).dropna(how="all")[conds]
        md += ["## Robustness: accuracy on 7,000 test images degraded before preprocessing\n",
               r.round(4).to_markdown(), "",
               "Drop vs clean:\n", r.sub(r["clean"], axis=0).drop(columns="clean").round(4).to_markdown(), ""]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        w = 0.8 / len(r)
        for k, p in enumerate(r.index):
            ax.bar(np.arange(len(conds)) + k * w - 0.4 + w / 2, r.loc[p], width=w - 0.02,
                   color=COLORS[p], label=p)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds)
        ax.set_ylim(max(0, r.values.min() - 0.08), r.values.max() + 0.03)
        ax.set_ylabel("accuracy (axis does not start at 0)"); ax.grid(axis="y", color=GRID, lw=0.8)
        ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_robustness.png"), dpi=150); plt.close(fig)

    gc = os.path.join(OUT, "gradcam.csv")
    if os.path.exists(gc):
        md += ["## Grad-CAM: share of attention on eyes/brows/mouth\n",
               pd.read_csv(gc).round(3).to_markdown(index=False), ""]
    q = os.path.join(OUT, "quality.csv")
    if os.path.exists(q):
        md += ["## Model-free image measurements (test images with a usable face)\n",
               pd.read_csv(q).round(2).to_markdown(index=False), ""]
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
