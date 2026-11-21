"""Per-class precision / recall / F1 of one model on RAVDESS (frame and clip level) and SyntFER (7-class test split),
from the logits cached by evaluate_ravdess.py and evaluate_hsemotion.py (no model is run here).

    python evaluation\\per_class_report.py [--model enet_b0_8_va_mtl]
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root

import argparse  # noqa: E402
import os  # noqa: E402

import numpy  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from evaluate_hsemotion import MODELS  # noqa: E402

EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]


def table(title, y, p, extra=None):
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=range(7), zero_division=0)
    cm = confusion_matrix(y, p, labels=range(7))
    head = "| class | precision | recall | F1 | n | most often mistaken for |"
    lines = ["### " + title, "", "accuracy %.1f%%, macro-F1 %.1f%%" % (100 * (y == p).mean(), 100 * f1.mean()), "",
             head + (" " + " | ".join(extra[0]) + " |" if extra else ""), "|---" * (6 + (len(extra[0]) if extra else 0))
             + "|"]
    for i, e in enumerate(EMOTIONS):
        row = cm[i].copy()
        row[i] = 0
        j = int(row.argmax())
        line = "| %s | %.0f%% | %.0f%% | %.0f%% | %d | %s (%.0f%%) |" % (
            e, 100 * pr[i], 100 * rc[i], 100 * f1[i], n[i], EMOTIONS[j], 100 * row[j] / max(cm[i].sum(), 1))
        if extra:
            line += " " + " | ".join(extra[1][i]) + " |"
        lines.append(line)
    return lines + [""]


def softmax7(logits, classes):
    z = logits[:, [classes.index(e) for e in EMOTIONS]]
    z = numpy.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="enet_b0_8_va_mtl")
    parser.add_argument("--results", default="results")
    parser.add_argument("--scale", type=float, default=1.25)
    args = parser.parse_args()
    classes = MODELS[args.model][1]
    md = ["# Per-class results: %s" % args.model, "",
          "Precision: of the frames/clips/images the model labelled X, the share that really are X. "
          "Recall: of the real X, the share the model found.", ""]

    d = numpy.load(os.path.join(args.results, "ravdess", "ravdess_frames.npz"))
    cy = numpy.array([EMOTIONS.index(e) if e in EMOTIONS else -1 for e in d["clip_emotion"]])
    frames = numpy.where(d["detected"] & (cy[d["clip"]] >= 0))[0]
    probs = softmax7(numpy.load(os.path.join(args.results, "ravdess", "logits_%s_s%.2f.npy" % (args.model,
                                                                                             args.scale))), classes)
    clip = d["clip"][frames]
    md += table("RAVDESS, frame level (%d frames at 15 fps; what the avatar would show, no smoothing)" % len(frames),
                cy[clip], probs.argmax(1))
    clips = numpy.unique(clip)
    pc = numpy.stack([probs[clip == c].mean(0) for c in clips]).argmax(1)
    yc, inten = cy[clips], d["clip_intensity"][clips]
    by_int = [["%.0f%%" % (100 * ((pc == i) & (yc == i) & (inten == k)).sum() / max(((yc == i) & (inten == k)).sum(),
                                                                                     1))
               if ((yc == i) & (inten == k)).any() else "-" for k in (1, 2)] for i in range(7)]
    md += table("RAVDESS, clip level (%d clips, mean probability over the clip)" % len(clips), yc, pc,
                (["recall normal intensity", "recall strong intensity"], by_int))

    s = numpy.load(os.path.join(args.results, "syntfer_features.npz"))
    det = s["detected"]
    y = s["labels"][det]
    strata = numpy.array(["%s|%d" % (a, b) for a, b in zip(s["subsets"][det], y)])
    _, te = train_test_split(numpy.arange(len(y)), test_size=0.2, random_state=0, stratify=strata)
    logits = numpy.load(os.path.join(args.results, "hsemotion", "logits_%s.npy" % args.model))
    md += table("SyntFER, 7-class test split (%d images)" % len(te), y[te], softmax7(logits, classes)[te].argmax(1))

    out = os.path.join(args.results, "per_class_%s.md" % args.model)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print("Wrote", out)


if __name__ == "__main__":
    main()
