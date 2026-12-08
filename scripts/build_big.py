"""Build a large, balanced, leakage-safe training set ("trainbig") and its 112 px colour cache.

  1. Every exact/pHash duplicate group (data/groups_exact.csv) gets its majority label; groups
     with a tied vote are dropped.
  2. Groups that contain a val/test image are excluded, and so is any candidate whose
     representative is a copy of a val/test image: pHash Hamming <= 8 (plain or mirrored), or
     <= 4 against any rotation of the val/test image (every 3 deg in +-45; fer.rotdup).
     FER2025 holds the creator's rotated copies, which plain pHash misses: a first version
     that only used plain Hamming <= 6 leaked rotated copies of ~27% of test images.
  3. PER_CLASS groups per class, one representative image each (an image carrying the
     majority label), sampled at random.
  4. Cache: data/cache/trainbig_base.npy (N,112,112,3 uint8, LANCZOS resize, same as `base`)
     and data/cache/trainbig_meta.csv.

Usage: python scripts/build_big.py [PER_CLASS=28000]
"""
import io
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fer.data import load_index  # noqa: E402
from fer.preprocess import CANVAS  # noqa: E402
from make_splits import _pm1, hamming_pairs  # noqa: E402
from fer.rotdup import matches, rotated_hashes  # noqa: E402

D = lambda *p: os.path.join(ROOT, "data", *p)  # noqa: E731
SEED = 0


def select(per_class):
    idx = load_index(D("index.csv"))
    idx["group"] = pd.read_csv(D("groups_exact.csv")).group.values
    counts = idx.groupby(["group", "label"]).size().unstack(fill_value=0)
    tied = counts.eq(counts.max(1), axis=0).sum(1) > 1
    glabel = counts.idxmax(1)[~tied]
    sp = pd.read_csv(D("splits.csv"), dtype={"key": str, "phash": str, "phash_flip": str})
    held = sp[sp.split.isin(["val", "test"])]
    excluded = set(held.group)
    glabel = glabel[~glabel.index.isin(excluded)]
    print(f"groups {len(counts)}, tied {tied.sum()}, excluded (contain val/test) {len(excluded)}, "
          f"candidates {len(glabel)}", flush=True)

    # one representative per candidate group, carrying the majority label
    idx["glabel"] = idx.group.map(glabel)
    cand = idx[idx.glabel.notna() & (idx.label == idx.glabel)]
    reps = cand.sample(frac=1, random_state=SEED).groupby("group").head(1)

    # near-duplicate exclusion against val/test (Hamming <= 6, plain or mirrored)
    t = time.time()
    _, near = hamming_pairs(reps.phash, held.phash, held.phash_flip, -1, chunk=2048)
    reps = reps[near > 8]
    print(f"near-dup exclusion (plain <= 8): removed {(near <= 8).sum()} ({time.time() - t:.0f}s)", flush=True)
    t = time.time()
    Q = np.concatenate([np.load(D("cache", f"{s}_rothash.npy")) if os.path.exists(D("cache", f"{s}_rothash.npy"))
                        else rotated_hashes(np.load(D("cache", f"{s}_base.npy"), mmap_mode="r")) for s in ("val", "test")])
    hit = matches(Q, _pm1(reps.phash), _pm1(reps.phash_flip))
    reps = reps[~hit]
    print(f"rotation-aware exclusion: removed {hit.sum()} ({time.time() - t:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    out = []
    for c in range(7):
        sub = reps[reps.label == c]
        k = min(per_class, len(sub))
        out.append(sub.iloc[rng.choice(len(sub), k, replace=False)])
        print(f"class {c}: {len(sub)} available, using {k}", flush=True)
    big = pd.concat(out).sample(frac=1, random_state=SEED).reset_index(drop=True)
    big["split"] = "trainbig"
    big.to_csv(D("splits_big.csv"), index=False)
    return big


def cache(big):
    n = len(big)
    arr = np.lib.format.open_memmap(D("cache", "trainbig_base.npy"), "w+", np.uint8, (n, CANVAS, CANVAS, 3))
    fh = {}
    t = time.time()
    for i, r in enumerate(big.itertuples()):
        f = fh.get(r.tar) or fh.setdefault(r.tar, open(D("raw", r.tar), "rb"))
        f.seek(int(r.offset))
        x = np.asarray(Image.open(io.BytesIO(f.read(int(r.size)))).convert("RGB"))
        arr[i] = cv2.resize(x, (CANVAS, CANVAS), interpolation=cv2.INTER_LANCZOS4)
        if i % 20000 == 0:
            print(f"cache {i}/{n} {time.time() - t:.0f}s", flush=True)
    arr.flush()
    big[["key", "tar", "label", "fmt", "mode", "group"]].to_csv(D("cache", "trainbig_meta.csv"), index=False)
    print(f"cache done {n} images {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    b = select(int(sys.argv[1]) if len(sys.argv) > 1 else 28000)
    cache(b)
