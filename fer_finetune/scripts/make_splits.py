"""Build leakage-safe train/val/test splits for the preprocessing experiments.

Stage 1 (scripts/group_duplicates.py) linked exact copies and identical perceptual
hashes (incl. mirrored) over the whole dataset. Here, on a sampled pool:
  1. Label each stage-1 group by majority vote; drop groups whose vote is tied.
  2. Sample POOL groups per class, one representative image each.
  3. Link representatives whose pHash Hamming distance (min over plain/mirrored) is
     <= MAX_D. This catches re-crops, adjacent video frames and re-rotated copies the
     exact hashes missed. Calibration on the pool: pairs at d<=6 share a label 75% of
     the time (random pairs: 14%) and are visibly the same picture; at d>=10 they are
     unrelated faces. (Model embeddings were tried first and rejected: an emotion
     network puts *different people with the same expression* at cosine > 0.9.)
  4. Keep one image per linked group and assign whole groups to train/val/test.

Usage: python scripts/make_splits.py [MAX_D]   -> data/pool.csv, data/splits.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fer.data import load_index  # noqa: E402

POOL_PER_CLASS = 15000
SPLIT_PER_CLASS = {"train": 5000, "val": 700, "test": 2500}
SEED = 0
D = lambda *p: os.path.join(ROOT, "data", *p)  # noqa: E731


def sample_pool():
    idx = load_index(D("index.csv"))
    idx["group"] = pd.read_csv(D("groups_exact.csv")).group.values
    counts = idx.groupby(["group", "label"]).size().unstack(fill_value=0)
    tied = counts.eq(counts.max(1), axis=0).sum(1) > 1
    glabel = counts.idxmax(1)[~tied]
    print(f"stage-1 groups {len(counts)}, tied-vote groups dropped {tied.sum()}")
    rng = np.random.default_rng(SEED)
    reps = []
    for c in range(7):
        gs = rng.choice(glabel.index[glabel.values == c].to_numpy(), POOL_PER_CLASS, replace=False)
        cand = idx[idx.group.isin(gs) & (idx.label == c)]
        reps.append(cand.sample(frac=1, random_state=SEED + c).groupby("group").head(1))
    pool = pd.concat(reps).reset_index(drop=True)
    pool.to_csv(D("pool.csv"), index=False)
    return pool


def _pm1(hexes):
    b = np.array([[int(c, 16) >> k & 1 for c in h for k in (3, 2, 1, 0)] for h in hexes], np.float32)
    return torch.from_numpy(2 * b - 1)


def hamming_pairs(a_hash, b_hash, b_flip, max_d, same=False, chunk=4096):
    """Pairs (i, j, d) with min(hamming(a_i, b_j), hamming(a_i, flip(b_j))) <= max_d,
    and each a_i's nearest distance into b. Hamming = (64 - <x, y>) / 2 for +-1 bit vectors."""
    A, B, Bf = _pm1(a_hash), _pm1(b_hash), _pm1(b_flip)
    out, nearest = [], []
    for s in range(0, len(A), chunk):
        d = (64 - torch.maximum(A[s:s + chunk] @ B.T, A[s:s + chunk] @ Bf.T)) / 2
        if same:
            r = torch.arange(d.shape[0]); d[r, s + r] = 99
        nearest.append(d.min(1).values)
        i, j = torch.nonzero(d <= max_d, as_tuple=True)
        keep = (s + i) < j if same else torch.ones_like(i, dtype=torch.bool)
        out.append(torch.stack([s + i[keep], j[keep], d[i[keep], j[keep]].long()], 1))
    return torch.cat(out).numpy(), torch.cat(nearest).numpy()


def main(max_d=6):
    pool = sample_pool()
    n = len(pool)
    pairs, _ = hamming_pairs(pool.phash, pool.phash, pool.phash_flip, max_d, same=True)
    _, comp = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                                   directed=False)
    pool["ngroup"] = comp
    sizes = pool.ngroup.value_counts()
    print(f"pool {n}; Hamming<={max_d} links {len(pairs)} -> {len(sizes)} groups; largest {sizes.head(4).tolist()}")

    rng = np.random.default_rng(SEED)
    one = pool.sample(frac=1, random_state=SEED).groupby("ngroup").head(1)
    order = dict(zip(one.ngroup, rng.permutation(len(one))))
    one = one.assign(r=one.ngroup.map(order)).sort_values("r")
    rows = []
    for c in range(7):
        sub = one[one.label == c]
        assert len(sub) >= sum(SPLIT_PER_CLASS.values()), f"class {c}: only {len(sub)} groups"
        start = 0
        for name, k in SPLIT_PER_CLASS.items():
            rows.append(sub.iloc[start:start + k].assign(split=name)); start += k
    out = pd.concat(rows).drop(columns=["r"]).reset_index(drop=True)
    out.to_csv(D("splits.csv"), index=False)
    print(out.groupby(["split", "label"]).size().unstack())
    print("PNG share by split x class:")
    print(out.assign(png=out.fmt.eq("PNG")).groupby(["split", "label"]).png.mean().unstack().round(2))

    # Leakage audit: nearest train image (pHash distance) for every test image.
    tr, te = out[out.split == "train"], out[out.split == "test"]
    _, near = hamming_pairs(te.phash, tr.phash, tr.phash_flip, -1)
    print("test->nearest-train pHash distance histogram (0..20):",
          np.bincount(np.minimum(near.astype(int), 20), minlength=21).tolist())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
