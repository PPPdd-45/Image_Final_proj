"""Stage 1 of the duplicate grouping, over the whole dataset.

Links two images when they share the exact bytes (sha1) or a perceptual hash in
either orientation (phash / phash_flip, which catches mirrored copies, recompressions
and rescales). Connected components = duplicate groups. Writes data/groups_exact.csv
(key, tar, group). Near-duplicates that change the hash (re-crops, adjacent video
frames) are merged later by scripts/make_splits.py using model embeddings.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fer.data import load_index  # noqa: E402


def main(index_csv, out_csv):
    df = load_index(index_csv)
    n = len(df)
    # Bipartite graph: image nodes 0..n-1, hash-value nodes after them.
    vals = pd.concat([("s" + df.sha1), ("p" + df.phash), ("p" + df.phash_flip)], ignore_index=True)
    codes, uniq = pd.factorize(vals)
    img = np.tile(np.arange(n), 3)
    g = coo_matrix((np.ones(len(img), np.int8), (img, n + codes)), shape=(n + len(uniq),) * 2)
    _, comp = connected_components(g, directed=False)
    grp = pd.factorize(comp[:n])[0]
    out = pd.DataFrame({"key": df.key, "tar": df.tar, "label": df.label, "group": grp})
    out.to_csv(out_csv, index=False)

    sizes = out.group.value_counts()
    nlab = out.groupby("group").label.nunique()
    print(f"images {n}  groups {len(sizes)}")
    print("group size quantiles:", sizes.quantile([.5, .9, .99, .999]).to_dict(), "max", sizes.max())
    print("largest groups:", sizes.head(8).tolist())
    print(f"groups whose images carry >1 label: {(nlab > 1).sum()} "
          f"({out.group.isin(nlab[nlab > 1].index).sum()} images)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
