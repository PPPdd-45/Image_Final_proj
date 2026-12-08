"""Overall FER2025 test accuracy of the base models (seeds 0, 1) with conditional CLAHE at a range of
contrast-score thresholds (CLAHE at prediction time only; no retraining).

Usage: python scripts/clahe_test_sweep.py -> outputs/clahe_threshold_test_sweep.csv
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
from fer.photo import clahe  # noqa: E402
from train import GPUBatcher, predict  # noqa: E402

CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")
THRESHOLDS = [0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.01]  # 1.01 = every photo


def main():
    dev = best_device()
    X = np.load(os.path.join(CACHE, "test_base.npy"))
    y = pd.read_csv(os.path.join(CACHE, "test_meta.csv")).label.to_numpy()
    score = np.load(os.path.join(CACHE, "test_contrast.npy"))
    Xc = np.stack([clahe(x) for x in X])
    corr = []
    for run in ("base_s0", "base_s1"):
        m = make_7class_head(load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev))
        m.load_state_dict(torch.load(os.path.join(OUT, "runs", run, "best.pt"), map_location=dev))
        b = GPUBatcher(dev, 112)
        corr.append((predict(m, torch.from_numpy(X), b).argmax(1).numpy() == y,
                     predict(m, torch.from_numpy(Xc), b).argmax(1).numpy() == y))
    rows = []
    for t in THRESHOLDS:
        low = score < t
        acc = np.mean([np.where(low, c1, c0).mean() for c0, c1 in corr])
        rows.append({"threshold": t, "affected": int(low.sum()), "pct": round(low.mean() * 100, 1),
                     "acc": round(acc * 100, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "clahe_threshold_test_sweep.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
