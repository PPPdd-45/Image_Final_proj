"""2x2 comparison: amount of training data (35k vs 195k leakage-safe) x augmentation (none vs flip/crop).

Single models, seed 0 only, so every cell is trained the same way:
  noaug_s0 (35k, no aug)   base_s0 (35k, aug)   bignoaug_s0 (195k, no aug)   big_s0 (195k, aug)
Scored on the full test set and the strict subset (no copy in any training set), with and without
mirrored-photo averaging. Paired bootstrap 95% CIs for the four effects.

Usage: python scripts/compare_data_aug.py  -> outputs/data_aug_results.md, outputs/data_aug_eval.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from train import GPUBatcher, predict  # noqa: E402

CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")
RUNS = {("35k", "no aug"): "noaug_s0", ("35k", "aug"): "base_s0",
        ("195k", "no aug"): "bignoaug_s0", ("195k", "aug"): "big_s0"}


def boot(ca, cb, n=2000):
    d = cb.astype(float) - ca
    idx = np.random.default_rng(0).integers(0, len(d), (n, len(d)))
    return d.mean() * 100, *(np.percentile(d[idx].mean(1), [2.5, 97.5]) * 100)


def main():
    dev = best_device()
    X = np.load(os.path.join(CACHE, "test_base.npy"))
    Xf = np.ascontiguousarray(X[:, :, ::-1])
    y = pd.read_csv(os.path.join(CACHE, "test_meta.csv")).label.to_numpy()
    strict = np.load(os.path.join(CACHE, "test_strict_mask.npy"))
    correct = {}
    for key, run in RUNS.items():
        model = make_7class_head(load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev))
        model.load_state_dict(torch.load(os.path.join(OUT, "runs", run, "best.pt"), map_location=dev))
        b = GPUBatcher(dev, 112)
        p = torch.softmax(predict(model, torch.from_numpy(X), b), 1).numpy()
        pf = torch.softmax(predict(model, torch.from_numpy(Xf), b), 1).numpy()
        correct[key + ("single",)] = p.argmax(1) == y
        correct[key + ("+ mirror",)] = (p + pf).argmax(1) == y
        print("scored", run, flush=True)

    rows = [{"data": d, "augmentation": a, "variant": v, "acc": c.mean() * 100, "acc_strict": c[strict].mean() * 100}
            for (d, a, v), c in correct.items()]
    acc = pd.DataFrame(rows)
    acc.to_csv(os.path.join(OUT, "data_aug_eval.csv"), index=False)

    effects = []
    for v in ("single", "+ mirror"):
        for name, a, b in [("augmentation, 35k", ("35k", "no aug"), ("35k", "aug")),
                           ("augmentation, 195k", ("195k", "no aug"), ("195k", "aug")),
                           ("more data, no aug", ("35k", "no aug"), ("195k", "no aug")),
                           ("more data, aug", ("35k", "aug"), ("195k", "aug"))]:
            ca, cb = correct[a + (v,)], correct[b + (v,)]
            m, lo, hi = boot(ca, cb)
            ms, los, his = boot(ca[strict], cb[strict])
            effects.append({"variant": v, "effect": name, "gain": f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]",
                            "gain_strict": f"{ms:+.1f} [{los:+.1f}, {his:+.1f}]"})
    md = ["## Accuracy, seed 0 single models (full test 17,500 / strict %d)\n" % strict.sum(),
          acc.round(2).to_markdown(index=False), "",
          "## Effects, points [95% paired bootstrap CI]\n", pd.DataFrame(effects).to_markdown(index=False)]
    open(os.path.join(OUT, "data_aug_results.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
