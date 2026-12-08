"""Model-based label cleaning for trainbig (confident-learning style, two folds).

  python scripts/clean_labels.py folds   -> data/cache/trainbig_fold{0,1}.npy (stratified halves)
  (train one model per fold on the OTHER half with --subset/--oof, see run_overnight.sh)
  python scripts/clean_labels.py flag    -> data/cache/trainbig_clean_idx.npy, outputs/label_issues.csv

An image is flagged as a likely label error when an out-of-fold model (which never trained on it)
  * gives its given label y a probability below t_y, and
  * gives another class j a probability of at least t_j,
where t_c = mean out-of-fold probability of class c over images labelled c (per-class
self-confidence, so classes the model finds hard are not over-flagged).
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def folds():
    y = pd.read_csv(os.path.join(CACHE, "trainbig_meta.csv")).label.to_numpy()
    rng = np.random.default_rng(0)
    f = np.zeros(len(y), int)
    for c in range(7):
        i = np.flatnonzero(y == c)
        f[rng.permutation(i)[len(i) // 2:]] = 1
    for k in (0, 1):
        np.save(os.path.join(CACHE, f"trainbig_fold{k}.npy"), np.flatnonzero(f == k))
    print("fold sizes", np.bincount(f))


def flag():
    meta = pd.read_csv(os.path.join(CACHE, "trainbig_meta.csv"))
    y = meta.label.to_numpy()
    P = np.full((len(y), 7), np.nan, np.float32)
    for k in (0, 1):
        d = os.path.join(OUT, "runs", f"fold{k}_s0")  # trained on the other fold, predicted fold k
        P[np.load(os.path.join(d, "oof_idx.npy"))] = np.load(os.path.join(d, "oof_probs.npy"))
    assert not np.isnan(P).any()
    t = np.array([P[y == c, c].mean() for c in range(7)])
    py = P[np.arange(len(y)), y]
    other = P.copy(); other[np.arange(len(y)), y] = -1
    j = other.argmax(1)
    issue = (py < t[y]) & (other[np.arange(len(y)), j] >= t[j])
    keep = np.flatnonzero(~issue)
    np.save(os.path.join(CACHE, "trainbig_clean_idx.npy"), keep)
    oof_acc = (P.argmax(1) == y).mean()
    print(f"out-of-fold accuracy {oof_acc:.4f}; thresholds {np.round(t, 3).tolist()}")
    print(f"flagged {issue.sum()} of {len(y)} ({issue.mean():.1%}); keeping {len(keep)}")
    tab = pd.crosstab(pd.Series(np.array(CLASSES)[y[issue]], name="given"),
                      pd.Series(np.array(CLASSES)[j[issue]], name="model says"))
    print(tab)
    meta.assign(oof_pred=P.argmax(1), p_given=py, suggested=j, p_suggested=other[np.arange(len(y)), j],
                issue=issue).to_csv(os.path.join(OUT, "label_issues.csv"), index=False)
    print("flag rate by class:", pd.Series(issue).groupby(y).mean().round(3).set_axis(CLASSES).to_dict())


if __name__ == "__main__":
    {"folds": folds, "flag": flag}[sys.argv[1]]()
