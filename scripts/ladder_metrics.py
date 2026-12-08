"""Macro precision / recall / F1 (and accuracy) for each step of the improvement ladder.

Single-model steps are averaged over seeds 0 and 1 (as in big_results.md); "+ mirror" averages the
softmax of the image and its horizontal mirror; the ensemble averages both seeds' mirrored softmax.
Reported on the full test set (17,500) and the strict subset (no copy in any training set).

Usage: python scripts/ladder_metrics.py -> outputs/ladder_metrics.md, outputs/ladder_metrics.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fer.constants import FER_TO_HSE  # noqa: E402
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from train import GPUBatcher, predict  # noqa: E402

CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")
MODEL = os.path.join(ROOT, "models", "enet_b0_8_va_mtl.pt")

STEPS = [  # (step, technique, run family, variant)
    ("0", "Pretrained, no fine-tuning (zero-shot)", "zeroshot", "single"),
    ("1", "Fine-tune, no augmentation", "noaug", "single"),
    ("2", "+ augmentation", "base", "single"),
    ("3", "+ mirrored-photo averaging", "base", "mirror"),
    ("4", "+ more data, copies removed (195k)", "big", "mirror"),
    ("5", "+ label cleaning (dropped)", "bigclean", "mirror"),
    ("6", "Step 4 + 2-model averaging", "big", "ensemble"),
]


def scores(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return np.array([(pred == y).mean(), p, r, f]) * 100


def main():
    dev = best_device()
    X = np.load(os.path.join(CACHE, "test_base.npy"))
    Xf = np.ascontiguousarray(X[:, :, ::-1])
    y = pd.read_csv(os.path.join(CACHE, "test_meta.csv")).label.to_numpy()
    strict = np.load(os.path.join(CACHE, "test_strict_mask.npy"))

    probs = {}  # family -> list over seeds of (p, p_mirror)
    zs = load_hsemotion(MODEL, dev).eval()
    probs["zeroshot"] = [(torch.softmax(predict(zs, torch.from_numpy(X), GPUBatcher(dev, 224))[:, FER_TO_HSE], 1)
                          .numpy(), None)]
    print("scored zeroshot", flush=True)
    for fam in ("noaug", "base", "big", "bigclean"):
        probs[fam] = []
        for s in (0, 1):
            m = make_7class_head(load_hsemotion(MODEL, dev))
            m.load_state_dict(torch.load(os.path.join(OUT, "runs", f"{fam}_s{s}", "best.pt"), map_location=dev))
            b = GPUBatcher(dev, 112)
            p = torch.softmax(predict(m, torch.from_numpy(X), b), 1).numpy()
            pf = torch.softmax(predict(m, torch.from_numpy(Xf), b), 1).numpy()
            probs[fam].append((p, (p + pf) / 2))
            print("scored", fam, s, flush=True)

    rows = []
    for step, tech, fam, var in STEPS:
        if var == "ensemble":
            preds = [np.mean([pm for _, pm in probs[fam]], 0).argmax(1)]
        else:
            preds = [(p if var == "single" else pm).argmax(1) for p, pm in probs[fam]]
        full = np.mean([scores(y, q) for q in preds], 0)
        st = np.mean([scores(y[strict], q[strict]) for q in preds], 0)
        rows.append({"step": step, "technique": tech,
                     "accuracy": full[0], "precision": full[1], "recall": full[2], "f1": full[3],
                     "accuracy_strict": st[0], "precision_strict": st[1], "recall_strict": st[2], "f1_strict": st[3]})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "ladder_metrics.csv"), index=False)
    md = ("## Improvement ladder: macro-averaged precision / recall / F1 (%%)\n"
          "Full test 17,500 images; *_strict: %d images with no copy in any training set.\n\n" % strict.sum()
          + r.round(1).to_markdown(index=False))
    open(os.path.join(OUT, "ladder_metrics.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
