"""Leakage audit: share of test images with a rotated (<=4) or plain (<=8) pHash copy in a training split.

Usage: python scripts/audit_leak.py [splits_csv=data/splits_big.csv]
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fer.rotdup import min_distance  # noqa: E402
from make_splits import _pm1, hamming_pairs  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "splits_big.csv")
tr = pd.read_csv(path, dtype={"phash": str, "phash_flip": str})
Q = np.load(os.path.join(ROOT, "data", "cache", "test_rothash.npy"))
R, Rf = _pm1(tr.phash), _pm1(tr.phash_flip)
drot, _ = min_distance(Q, R, Rf)
sp = pd.read_csv(os.path.join(ROOT, "data", "splits.csv"), dtype={"phash": str, "phash_flip": str})
te = sp[sp.split == "test"]
_, d0 = hamming_pairs(te.phash, tr.phash, tr.phash_flip, -1, chunk=1024)
leak = (drot <= 4) | (d0 <= 8)
print(f"{os.path.basename(path)}: {len(tr)} train images; test images with a copy: {leak.sum()} ({leak.mean():.2%})")
