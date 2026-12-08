"""Average inference time per photo for each step of the improvement ladder (Apple M4, MPS).

Run on an otherwise idle machine. Inputs are the cached 112x112 test photos (decoding and
face cropping are not included; the zero-shot model upsamples to 224 px as in evaluation).
Two settings per step:
  * batch 1: one photo at a time (an app that labels photos as they arrive), median over photos
  * batch 256: throughput when labelling a large folder, total time / photos
A step's cost = number of forward passes (models x 2 if mirrored) at its resolution.

Usage: python scripts/ladder_timing.py -> outputs/ladder_timing.md, outputs/ladder_timing.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fer.constants import FER_TO_HSE  # noqa: E402
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from train import GPUBatcher  # noqa: E402

CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")
MODEL = os.path.join(ROOT, "models", "enet_b0_8_va_mtl.pt")
STEPS = [  # step, technique, runs, mirror, res
    ("0", "Pretrained, no fine-tuning (zero-shot)", [None], False, 224),
    ("1", "Fine-tune, no augmentation", ["noaug_s0"], False, 112),
    ("2", "+ augmentation", ["base_s0"], False, 112),
    ("3", "+ mirrored-photo averaging", ["base_s0"], True, 112),
    ("4", "+ more data, copies removed (195k)", ["big_s0"], True, 112),
    ("5", "+ label cleaning (dropped)", ["bigclean_s0"], True, 112),
    ("6", "Step 4 + 2-model averaging", ["big_s0", "big_s1"], True, 112),
]
N1, NB, BS = 300, 4096, 256


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    dev = best_device()
    X = torch.from_numpy(np.load(os.path.join(CACHE, "test_base.npy"), mmap_mode="r")[:NB].copy())
    rows = []
    for step, tech, runs, mirror, res in STEPS:
        models = []
        for r in runs:
            if r is None:
                models.append(load_hsemotion(MODEL, dev).eval())
            else:
                m = make_7class_head(load_hsemotion(MODEL, dev))
                m.load_state_dict(torch.load(os.path.join(OUT, "runs", r, "best.pt"), map_location=dev))
                models.append(m.eval())
        b = GPUBatcher(dev, res)

        @torch.no_grad()
        def infer(xb):
            x = b(xb, augment=False)
            xs = [x, x.flip(3)] if mirror else [x]
            p = sum(torch.softmax(m(v)[:, FER_TO_HSE] if runs[0] is None else m(v), 1) for m in models for v in xs)
            return p.argmax(1).cpu()

        for i in range(20):  # warm-up
            infer(X[i:i + 1]); infer(X[:BS])
        t1 = []
        for i in range(N1):
            sync(dev); t = time.perf_counter(); infer(X[i:i + 1]); sync(dev)
            t1.append(time.perf_counter() - t)
        sync(dev); t = time.perf_counter()
        for s in range(0, NB, BS):
            infer(X[s:s + BS])
        sync(dev); tb = time.perf_counter() - t
        rows.append({"step": step, "technique": tech, "passes": len(models) * (2 if mirror else 1), "res": res,
                     "ms_per_photo_batch1": np.median(t1) * 1000, "ms_per_photo_batch256": tb / NB * 1000,
                     "photos_per_s_batch256": NB / tb})
        print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "ladder_timing.csv"), index=False)
    md = ("## Inference time per photo (Apple M4, MPS; cached 112 px inputs)\n\n"
          + r.round(2).to_markdown(index=False))
    open(os.path.join(OUT, "ladder_timing.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
