"""Check the setup: model loads, head shape, device, zero-shot accuracy on a sample.

Usage (from fer_finetune/): python scripts/smoke_test.py [--n 2000]
Needs data/index.csv (scripts/build_index.py).
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fer.constants import FER_CLASSES, FER_TO_HSE  # noqa: E402
from fer.data import TarImageDataset, eval_transform, load_index  # noqa: E402
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    dev = best_device()
    model = load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev).eval()
    print("device:", dev, "| model:", type(model).__name__, "| head:", model.classifier)
    assert model.classifier.in_features == 1280 and model.classifier.out_features == 10

    df = load_index(os.path.join(ROOT, "data/index.csv"))
    print("index rows:", len(df), "| formats:", df["fmt"].value_counts().to_dict(),
          "| modes:", df["mode"].value_counts().to_dict())
    sample = df.sample(n=min(args.n, len(df)), random_state=0)
    dl = DataLoader(TarImageDataset(sample, os.path.join(ROOT, "data/raw"), eval_transform()),
                    batch_size=64, num_workers=2)

    preds, labels = [], []
    with torch.no_grad():
        for x, y in dl:
            logits = model(x.to(dev))[:, FER_TO_HSE]  # 7 matching emotions only
            preds.append(logits.argmax(1).cpu().numpy()); labels.append(y.numpy())
    preds, labels = np.concatenate(preds), np.concatenate(labels)
    print(f"zero-shot accuracy on {len(labels)} random images: {(preds == labels).mean():.3f}")
    for c, name in enumerate(FER_CLASSES):
        m = labels == c
        print(f"  {name:9s} n={m.sum():4d} acc={(preds[m] == c).mean():.3f}")

    m7 = make_7class_head(model)
    out = m7(torch.zeros(2, 3, 224, 224, device=dev))
    print("7-class head ok:", tuple(out.shape))


if __name__ == "__main__":
    main()
