"""Evaluation helpers for the preprocessing experiments.

  python scripts/evaluate.py zeroshot            pretrained model (no fine-tuning) at 224 px on
                                                 every pipeline's test cache -> outputs/zeroshot.csv
  python scripts/evaluate.py robustness          every fine-tuned run on the degraded test caches
                                                 (scripts/precompute.py --degrade ...) -> outputs/robustness.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fer.constants import FER_TO_HSE  # noqa: E402
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from fer.preprocess import PIPELINES  # noqa: E402
from train import GPUBatcher, predict  # noqa: E402

CACHE = os.path.join(ROOT, "data", "cache")
OUT = os.path.join(ROOT, "outputs")
MODEL = os.path.join(ROOT, "models", "enet_b0_8_va_mtl.pt")


def subsets(meta):
    """Boolean masks for slices of the test set worth reporting separately."""
    return {
        "all": np.ones(len(meta), bool),
        "face_crop": (meta.eye_dist >= 20).to_numpy(),           # face fills most of the 75 px frame
        "small_face_or_none": (meta.eye_dist < 20).to_numpy(),   # whole scenes / no detection
        "jpeg": meta.fmt.eq("JPEG").to_numpy(),
        "png": meta.fmt.eq("PNG").to_numpy(),
        "gray_src": meta["mode"].eq("L").to_numpy(),
        "color_src": ~meta["mode"].eq("L").to_numpy(),
        **({"true_color": (meta.saturation > 15).to_numpy(),          # visibly coloured (mean HSV S > 15)
            "gray_content": (meta.saturation <= 15).to_numpy()} if "saturation" in meta else {}),
    }


def score_rows(pred, y, meta, **tags):
    rows = []
    for name, m in subsets(meta).items():
        rows.append({**tags, "subset": name, "n": int(m.sum()), "acc": accuracy_score(y[m], pred[m]),
                     "macro_f1": f1_score(y[m], pred[m], average="macro")})
    return rows


def zeroshot():
    dev = best_device()
    model = load_hsemotion(MODEL, dev).eval()
    meta = pd.read_csv(os.path.join(CACHE, "test_meta.csv"))
    y = meta.label.to_numpy()
    rows = []
    for p in PIPELINES:
        X = torch.from_numpy(np.load(os.path.join(CACHE, f"test_{p}.npy")))
        logits = predict(model, X, GPUBatcher(dev, 224))[:, FER_TO_HSE]
        rows += score_rows(logits.argmax(1).numpy(), y, meta, pipeline=p)
        print(p, f"acc={rows[-7]['acc']:.4f} f1={rows[-7]['macro_f1']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "zeroshot.csv"), index=False)


def robustness():
    dev = best_device()
    rows = []
    for run in sorted(glob.glob(os.path.join(OUT, "runs", "*", "metrics.json"))):
        m = json.load(open(run))
        p, seed, res = m["pipeline"], m["seed"], m["args"]["res"]
        model = make_7class_head(load_hsemotion(MODEL, dev))
        model.load_state_dict(torch.load(os.path.join(os.path.dirname(run), "best.pt"), map_location=dev))
        for tag in ["testsub", "testsub-dark", "testsub-blur", "testsub-noisy_jpeg"]:
            f = os.path.join(CACHE, f"{tag}_{p}.npy")
            if not os.path.exists(f):
                continue
            meta = pd.read_csv(os.path.join(CACHE, f"{tag}_meta.csv"))
            pred = predict(model, torch.from_numpy(np.load(f)), GPUBatcher(dev, res)).argmax(1).numpy()
            cond = tag.split("-")[1] if "-" in tag else "clean"
            r = score_rows(pred, meta.label.to_numpy(), meta, pipeline=p, seed=seed, condition=cond)
            rows += r
            print(p, seed, cond, f"acc={r[0]['acc']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "robustness.csv"), index=False)


if __name__ == "__main__":
    {"zeroshot": zeroshot, "robustness": robustness}[sys.argv[1]]()
