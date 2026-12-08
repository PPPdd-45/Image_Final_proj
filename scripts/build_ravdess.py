"""Cache the RAVDESS face crops (ravdess_split224/, split by actor) at 112 px, like FER2025 `base`.

  data/cache/rav_{train,val,test}_base.npy   (N,112,112,3) uint8, LANCZOS resize from 224
  data/cache/rav_{train,val,test}_meta.csv   file, label, emotion, actor, clip, t, keep
  data/cache/rav_trainf_idx.npy              rows of rav_train with keep == 1 (= train_filtered/)

Label order (anger, disgust, fear, happiness, neutral, sadness, surprise) equals the FER2025 order
(Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise), so FER2025-trained heads apply directly.
Usage: python scripts/build_ravdess.py
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fer.preprocess import CANVAS  # noqa: E402

SRC = os.path.join(ROOT, "ravdess_split224")
CACHE = os.path.join(ROOT, "data", "cache")


def main():
    lab = pd.read_csv(os.path.join(SRC, "labels.csv"))
    for split in ("train", "val", "test"):
        d = lab[lab.split == split].reset_index(drop=True)
        X = np.empty((len(d), CANVAS, CANVAS, 3), np.uint8)
        for i, f in enumerate(d.file):
            x = np.asarray(Image.open(os.path.join(SRC, f)).convert("RGB"))
            X[i] = cv2.resize(x, (CANVAS, CANVAS), interpolation=cv2.INTER_LANCZOS4)
        np.save(os.path.join(CACHE, f"rav_{split}_base.npy"), X)
        d.to_csv(os.path.join(CACHE, f"rav_{split}_meta.csv"), index=False)
        if split == "train":
            np.save(os.path.join(CACHE, "rav_trainf_idx.npy"), np.flatnonzero(d.keep.to_numpy() == 1))
        print(split, len(d), "clips", d["clip"].nunique(), "actors", sorted(d.actor.unique()), flush=True)


if __name__ == "__main__":
    main()
