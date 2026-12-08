"""Run every preprocessing pipeline once over the split images and cache the results.

Usage: python scripts/precompute.py [--splits data/splits.csv] [--out data/cache]
       [--only SPLIT] [--degrade NAME]   (degrade the source image before preprocessing)

Writes, per split:
  <out>/<split>_<pipeline>.npy   uint8, N x 112 x 112 x 3 (base) or N x 112 x 112 (gray pipelines)
  <out>/<split>_meta.csv         labels + landmark info (pts in source px, eye distance, align_ok)
"""
import argparse
import io
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fer import preprocess as P  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")


# Synthetic capture degradations for the robustness test (applied to the source image).
def _dark(x, rng):        # under-exposure + low contrast
    y = 255.0 * (x / 255.0) ** 2.2
    return np.clip(0.55 * y + 10, 0, 255).astype(np.uint8)


def _blur(x, rng):        # defocus / motion-ish blur + resolution loss
    h, w = x.shape[:2]
    y = cv2.GaussianBlur(x, (0, 0), 1.3)
    y = cv2.resize(y, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR)


def _noisy_jpeg(x, rng):  # sensor noise + heavy JPEG compression
    y = np.clip(x + rng.normal(0, 10, x.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(y, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 20])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


DEGRADATIONS = {"dark": _dark, "blur": _blur, "noisy_jpeg": _noisy_jpeg}

_fh = {}
_pre = None


def _init():
    global _pre
    cv2.setNumThreads(1)
    _pre = {n: P.make(n) for n in P.PIPELINES}


def _read(tar, off, size):
    f = _fh.get(tar)
    if f is None:
        f = _fh[tar] = open(os.path.join(RAW, tar), "rb")
    f.seek(off)
    return np.asarray(Image.open(io.BytesIO(f.read(size))).convert("RGB"))


def _work(args):
    i, tar, off, size, degrade = args
    x = _read(tar, off, size)
    if degrade:
        x = DEGRADATIONS[degrade](x, np.random.default_rng(i))
    det = _pre["full"]
    pts = det.landmarks(x)
    eye = det.last_eye_dist
    use = pts if (pts is not None and eye >= det.min_eye_dist) else False
    outs, align_ok = {}, None
    for name, pre in _pre.items():
        y, ok = pre(x, pts=use)
        outs[name] = y if name == "base" else y[..., 0]
        if ok is not None:
            align_ok = ok
    return i, outs, (pts.reshape(-1).tolist() if pts is not None else [np.nan] * 10), eye, align_ok, x.shape[1], x.shape[0]


def run(split_df, split, out_dir, degrade=None, workers=8):
    n = len(split_df)
    tag = split if not degrade else f"{split}-{degrade}"
    arrs = {}
    for name in P.PIPELINES:
        shape = (n, P.CANVAS, P.CANVAS, 3) if name == "base" else (n, P.CANVAS, P.CANVAS)
        arrs[name] = np.lib.format.open_memmap(os.path.join(out_dir, f"{tag}_{name}.npy"), "w+", np.uint8, shape)
    meta = np.zeros((n, 14), np.float32)
    jobs = [(i, r.tar, int(r.offset), int(r.size), degrade) for i, r in enumerate(split_df.itertuples())]
    # Single process by default: ~135 img/s, and a multiprocessing.Pool run stalled on macOS.
    if workers <= 1:
        _init()
        pool, results = None, map(_work, jobs)
    else:
        pool = Pool(workers, initializer=_init)
        results = pool.imap_unordered(_work, jobs, chunksize=64)
    if True:
        for k, (i, outs, pts, eye, ok, w, h) in enumerate(results):
            for name, y in outs.items():
                arrs[name][i] = y
            meta[i] = [*pts, eye, float(ok), w, h]
            if k % 10000 == 0:
                print(f"{tag}: {k}/{n}", flush=True)
    if pool is not None:
        pool.close()
    for a in arrs.values():
        a.flush()
    m = split_df[["key", "tar", "label", "fmt", "mode"]].reset_index(drop=True).copy()
    cols = [f"{p}{a}" for p in ["reye_", "leye_", "nose_", "mouthr_", "mouthl_"] for a in "xy"]
    m[cols] = meta[:, :10]
    m["eye_dist"], m["align_ok"], m["src_w"], m["src_h"] = meta[:, 10], meta[:, 11] > 0, meta[:, 12], meta[:, 13]
    m.to_csv(os.path.join(out_dir, f"{tag}_meta.csv"), index=False)
    print(f"{tag}: done, align_ok rate {m.align_ok.mean():.3f}, detected {(m.eye_dist > 0).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=os.path.join(ROOT, "data", "splits.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "cache"))
    ap.add_argument("--degrade", choices=list(DEGRADATIONS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", help="process just this split name from the splits csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.splits, dtype={"key": str})
    splits = [a.only] if a.only else (["test"] if a.degrade else ["train", "val", "test"])
    for s in splits:
        run(df[df.split == s], s, a.out, a.degrade, a.workers)


if __name__ == "__main__":
    main()
