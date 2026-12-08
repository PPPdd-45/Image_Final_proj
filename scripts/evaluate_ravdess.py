"""RAVDESS test (actors 21-24, never seen in training): the improvement ladder, per frame and per clip.

Rows (single-model rows are averaged over seeds 0 and 1):
  0  pretrained HSEmotion, no fine-tuning (zero-shot, 224 px as on FER2025)
  0b our final FER2025 model (step 6: big_s0 + big_s1, mirrored) applied as-is, no RAVDESS training
  1  fine-tune on train_filtered, no augmentation                 rav_noaug
  2  + augmentation                                                rav_base
  3  + mirrored-photo averaging                                    rav_base, mirror
  4  + more data: start from the FER2025 195k model                rav_fer, mirror
  5  step 3 recipe trained on all train frames instead of train_filtered   rav_all, mirror
     (HSEmotion start, so it is compared with step 3: same recipe, different training frames)
  6  step 4 + 2-model averaging                                    rav_fer, both seeds, mirror
  7  step 6 + clip averaging (mean probability over a clip's frames; one answer per video)
Also a 2x2 table (start: HSEmotion vs FER2025) x (no aug vs aug), single models.
Metrics: accuracy, macro precision / recall / F1. 95% CIs by bootstrap over clips (frames of one
clip are not independent). Clip-level scores in *_clip columns.

Usage: python scripts/evaluate_ravdess.py -> outputs/ravdess_results.md, outputs/ravdess_eval.csv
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
    X = np.load(os.path.join(CACHE, "rav_test_base.npy"))
    Xf = np.ascontiguousarray(X[:, :, ::-1])
    meta = pd.read_csv(os.path.join(CACHE, "rav_test_meta.csv"))
    y = meta.label.to_numpy()
    clip_codes, clip = np.unique(meta["clip"].to_numpy(), return_inverse=True)
    n_clip = len(clip_codes)
    yc = np.zeros(n_clip, int); yc[clip] = y

    def clip_probs(p):
        s = np.zeros((n_clip, p.shape[1])); np.add.at(s, clip, p)
        return s / np.bincount(clip)[:, None]

    probs = {}
    zs = load_hsemotion(MODEL, dev).eval()
    probs["zeroshot"] = [(torch.softmax(predict(zs, torch.from_numpy(X), GPUBatcher(dev, 224))[:, FER_TO_HSE], 1)
                          .numpy(), None)]
    for fam in ("big", "rav_noaug", "rav_base", "rav_fer", "rav_fernoaug", "rav_all"):
        probs[fam] = []
        for s in (0, 1):
            path = os.path.join(OUT, "runs", f"{fam}_s{s}", "best.pt")
            if not os.path.exists(path):
                continue
            m = make_7class_head(load_hsemotion(MODEL, dev))
            m.load_state_dict(torch.load(path, map_location=dev))
            b = GPUBatcher(dev, 112)
            p = torch.softmax(predict(m, torch.from_numpy(X), b), 1).numpy()
            pf = torch.softmax(predict(m, torch.from_numpy(Xf), b), 1).numpy()
            probs[fam].append((p, (p + pf) / 2))
        print("scored", fam, len(probs[fam]), flush=True)

    def preds(fam, var):
        """list of per-frame probability arrays (one per seed, or one for the ensemble)"""
        if var == "ensemble":
            return [np.mean([pm for _, pm in probs[fam]], 0)]
        return [p if var == "single" else pm for p, pm in probs[fam]]

    steps = [("0", "Pretrained, no fine-tuning (zero-shot)", "zeroshot", "single", False),
             ("0b", "Our FER2025 final model as-is (no RAVDESS training)", "big", "ensemble", False),
             ("1", "Fine-tune on RAVDESS, no augmentation", "rav_noaug", "single", False),
             ("2", "+ augmentation", "rav_base", "single", False),
             ("3", "+ mirrored-photo averaging", "rav_base", "mirror", False),
             ("4", "+ more data: start from FER2025 195k model", "rav_fer", "mirror", False),
             ("5", "Step 3 trained on all frames (not filtered)", "rav_all", "mirror", False),
             ("6", "Step 4 + 2-model averaging", "rav_fer", "ensemble", False),
             ("7", "Step 6 + clip averaging (one answer per video)", "rav_fer", "ensemble", True)]
    rows, correct = [], {}
    for step, tech, fam, var, per_clip in steps:
        ps = preds(fam, var)
        fr = np.mean([metrics(y, p.argmax(1)) for p in ps], 0)
        cl = np.mean([metrics(yc, clip_probs(p).argmax(1)) for p in ps], 0)
        # per-frame correctness used for CIs: clip answer broadcast to its frames for the clip-averaged row
        correct[step] = np.mean([(clip_probs(p).argmax(1)[clip] if per_clip else p.argmax(1)) == y for p in ps], 0)
        rows.append({"step": step, "technique": tech,
                     "accuracy": fr[0], "precision": fr[1], "recall": fr[2], "f1": fr[3],
                     "acc_clip": cl[0], "f1_clip": cl[3]} if not per_clip else
                    {"step": step, "technique": tech, "accuracy": cl[0], "precision": cl[1], "recall": cl[2],
                     "f1": cl[3], "acc_clip": cl[0], "f1_clip": cl[3]})

    # bootstrap over clips: gain of each step vs the previous one
    rng = np.random.default_rng(0)
    B = rng.integers(0, n_clip, (2000, n_clip))
    frames_of = [np.flatnonzero(clip == c) for c in range(n_clip)]
    sums = {k: np.array([v[f].sum() for f in frames_of]) for k, v in correct.items()}
    counts = np.array([len(f) for f in frames_of])

    def gain(a, b):
        d = (sums[b] - sums[a])
        boot = d[B].sum(1) / counts[B].sum(1) * 100
        return f"{d.sum() / counts.sum() * 100:+.1f} [{np.percentile(boot, 2.5):+.1f}, {np.percentile(boot, 97.5):+.1f}]"

    prev = {"0b": "0", "1": "0", "2": "1", "3": "2", "4": "3", "5": "3", "6": "4", "7": "6"}
    for r in rows:
        r["accuracy gain vs"] = f"{prev[r['step']]}: {gain(prev[r['step']], r['step'])}" if r["step"] in prev else ""
    ladder = pd.DataFrame(rows)

    # 2x2: start model x augmentation, single models (seed mean), per frame
    two = []
    for start, fams in (("HSEmotion", ("rav_noaug", "rav_base")), ("FER2025 195k", ("rav_fernoaug", "rav_fer"))):
        r = {"start from": start}
        for aug, fam in zip(("no augmentation", "augmentation"), fams):
            ps = preds(fam, "single")
            r[aug] = np.mean([metrics(y, p.argmax(1))[0] for p in ps]) if ps else np.nan
            r[aug + " (F1)"] = np.mean([metrics(y, p.argmax(1))[3] for p in ps]) if ps else np.nan
        two.append(r)
    two = pd.DataFrame(two)

    ladder.to_csv(os.path.join(OUT, "ravdess_eval.csv"), index=False)
    md = ["## RAVDESS test: actors 21-24 (%d frames, %d clips), macro precision / recall / F1 (%%)\n" % (len(y), n_clip),
          "Per-frame scores; step 7 is per clip. acc_clip / f1_clip: same model, one answer per clip.\n"
          "Gains: points [95% CI, bootstrap over clips].\n",
          ladder.round(1).to_markdown(index=False), "",
          "## Start model x augmentation (single models, per frame accuracy and F1)\n",
          two.round(1).to_markdown(index=False)]
    open(os.path.join(OUT, "ravdess_results.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
