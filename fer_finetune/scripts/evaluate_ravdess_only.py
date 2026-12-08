"""RAVDESS ladder for the path WITHOUT FER2025: pretrained HSEmotion -> fine-tune on RAVDESS only.
Same metrics as evaluate_ravdess.py (macro P/R/F1, per frame; clip rows = one answer per clip;
gains with 95% bootstrap over clips). Writes outputs/ravdess_only_results.md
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


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return np.array([(pred == y).mean(), p, r, f]) * 100


def main():
    dev = best_device()
    X = np.load(os.path.join(CACHE, "rav_test_base.npy")); Xf = np.ascontiguousarray(X[:, :, ::-1])
    meta = pd.read_csv(os.path.join(CACHE, "rav_test_meta.csv")); y = meta.label.to_numpy()
    codes, clip = np.unique(meta["clip"].to_numpy(), return_inverse=True); nc = len(codes)
    yc = np.zeros(nc, int); yc[clip] = y
    cnt = np.bincount(clip)

    def cp(p):
        s = np.zeros((nc, 7)); np.add.at(s, clip, p); return s / cnt[:, None]

    zs = load_hsemotion(MODEL, dev).eval()
    P = {"zeroshot": [(torch.softmax(predict(zs, torch.from_numpy(X), GPUBatcher(dev, 224))[:, FER_TO_HSE], 1).numpy(),) * 2]}
    for fam in ("rav_noaug", "rav_base", "rav_all"):
        P[fam] = []
        for s in (0, 1):
            m = make_7class_head(load_hsemotion(MODEL, dev))
            m.load_state_dict(torch.load(os.path.join(OUT, "runs", f"{fam}_s{s}", "best.pt"), map_location=dev))
            b = GPUBatcher(dev, 112)
            p = torch.softmax(predict(m, torch.from_numpy(X), b), 1).numpy()
            pf = torch.softmax(predict(m, torch.from_numpy(Xf), b), 1).numpy()
            P[fam].append((p, (p + pf) / 2))

    def get(fam, var):
        if var == "ensemble":
            return [np.mean([pm for _, pm in P[fam]], 0)]
        return [p if var == "single" else pm for p, pm in P[fam]]

    steps = [("0", "Pretrained, no fine-tuning (zero-shot)", "zeroshot", "single", False, None),
             ("1", "Fine-tune on RAVDESS, no augmentation", "rav_noaug", "single", False, "0"),
             ("2", "+ augmentation", "rav_base", "single", False, "1"),
             ("3", "+ mirrored-photo averaging", "rav_base", "mirror", False, "2"),
             ("4", "+ 2-model averaging", "rav_base", "ensemble", False, "3"),
             ("5", "+ clip averaging (one answer per video)", "rav_base", "ensemble", True, "4"),
             ("alt", "Step 5 trained on all frames (not filtered)", "rav_all", "ensemble", True, "5"),
             ("0c", "Zero-shot + clip averaging (no training at all)", "zeroshot", "single", True, "0")]
    rows, corr = [], {}
    for st, tech, fam, var, per_clip, prev in steps:
        ps = get(fam, var)
        m = np.mean([metrics(yc, cp(p).argmax(1)) if per_clip else metrics(y, p.argmax(1)) for p in ps], 0)
        corr[st] = np.mean([(cp(p).argmax(1)[clip] if per_clip else p.argmax(1)) == y for p in ps], 0)
        rows.append({"step": st, "technique": tech, "accuracy": m[0], "precision": m[1], "recall": m[2], "f1": m[3],
                     "prev": prev})
    B = np.random.default_rng(0).integers(0, nc, (2000, nc))
    fr = [np.flatnonzero(clip == c) for c in range(nc)]
    sums = {k: np.array([v[f].sum() for f in fr]) for k, v in corr.items()}
    for r in rows:
        if r["prev"]:
            d = sums[r["step"]] - sums[r["prev"]]
            bt = d[B].sum(1) / cnt[B].sum(1) * 100
            r["accuracy gain"] = (f"vs {r['prev']}: {d.sum() / cnt.sum() * 100:+.1f} "
                                  f"[{np.percentile(bt, 2.5):+.1f}, {np.percentile(bt, 97.5):+.1f}]")
        else:
            r["accuracy gain"] = ""
        del r["prev"]
    md = ("## RAVDESS only (pretrained HSEmotion -> fine-tune on RAVDESS; no FER2025)\n"
          "Test actors 21-24; per frame except clip rows; points [95%% CI, bootstrap over clips]\n\n"
          + pd.DataFrame(rows).round(1).to_markdown(index=False))
    open(os.path.join(OUT, "ravdess_only_results.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
