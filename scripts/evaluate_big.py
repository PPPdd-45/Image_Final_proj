"""Compare run families on the 17,500-image test set: single model, flip test-time averaging
(original + mirrored image, softmax mean), and the seed ensemble (mean softmax over seeds, with flip).

Usage: python scripts/evaluate_big.py base big bigclean
Writes outputs/big_results.md and outputs/big_eval.csv. Differences are vs `base` single model,
paired bootstrap over test images (95% CI). Reported on the full test set and on the strict subset
(data/cache/test_strict_mask.npy: test images with no rotated/near copy in the original 35k train set;
trainbig excludes copies of every test image by construction).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fer.model import best_device, load_hsemotion, make_7class_head  # noqa: E402
from train import GPUBatcher, predict  # noqa: E402

CACHE, OUT = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "outputs")


def boot(ca, cb, n=2000):
    d = cb.astype(float) - ca
    idx = np.random.default_rng(0).integers(0, len(d), (n, len(d)))
    return d.mean(), *np.percentile(d[idx].mean(1), [2.5, 97.5])


def main():
    names = sys.argv[1:]
    dev = best_device()
    X = np.load(os.path.join(CACHE, "test_base.npy"))
    Xf = np.ascontiguousarray(X[:, :, ::-1])
    y = pd.read_csv(os.path.join(CACHE, "test_meta.csv")).label.to_numpy()
    probs = {}
    for name in names:
        for d in sorted(glob.glob(os.path.join(OUT, "runs", f"{name}_s*"))):
            if not os.path.exists(os.path.join(d, "metrics.json")):
                continue
            m = json.load(open(os.path.join(d, "metrics.json")))
            model = make_7class_head(load_hsemotion(os.path.join(ROOT, "models/enet_b0_8_va_mtl.pt"), dev))
            model.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location=dev))
            b = GPUBatcher(dev, m["args"]["res"])
            p = torch.softmax(predict(model, torch.from_numpy(X), b), 1).numpy()
            pf = torch.softmax(predict(model, torch.from_numpy(Xf), b), 1).numpy()
            probs[(name, m["seed"])] = (p, (p + pf) / 2)
            print("scored", d, flush=True)

    strict = np.load(os.path.join(CACHE, "test_strict_mask.npy"))
    ref = np.mean([probs[("base", s)][0].argmax(1) == y for s in (0, 1) if ("base", s) in probs], 0)
    rows = []
    for name in names:
        seeds = sorted(s for n, s in probs if n == name)
        if not seeds:
            continue
        variants = {"single": [probs[(name, s)][0] for s in seeds],
                    "single + flip": [probs[(name, s)][1] for s in seeds]}
        if len(seeds) > 1:
            variants["seed ensemble + flip"] = [np.mean([probs[(name, s)][1] for s in seeds], 0)]
        for v, ps in variants.items():
            correct = np.mean([p.argmax(1) == y for p in ps], 0)
            f1 = np.mean([f1_score(y, p.argmax(1), average="macro") for p in ps])
            dm, lo, hi = boot(ref, correct)
            sm, slo, shi = boot(ref[strict], correct[strict])
            rows.append({"run": name, "variant": v, "seeds": len(seeds), "acc": correct.mean(), "macro_f1": f1,
                         "d_vs_base": dm * 100, "ci_lo": lo * 100, "ci_hi": hi * 100,
                         "acc_strict": correct[strict].mean(), "d_strict": sm * 100, "ci_lo_strict": slo * 100,
                         "ci_hi_strict": shi * 100})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "big_eval.csv"), index=False)
    md = ("## Test set (17,500 images) and strict subset (%d images without copies in any training set);\n"
          "difference vs base single model, points [95%% CI]\n\n" % strict.sum()) + \
        r.round(4).to_markdown(index=False)
    open(os.path.join(OUT, "big_results.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
