"""Re-implementation of the FACS/EMFACS prototype + cosine-similarity emotion classifier of

    Aldenhoven, Nissen, Heinemann, Dogdu, Hanke, Jonas, Reimer.
    "Real-Time Emotion Recognition Performance of Mobile Devices: A Detailed Analysis of Camera and
    TrueDepth Sensors Using Apple's ARKit." Sensors 2026, 26(3), 1060. doi:10.3390/s26031060

applied to MediaPipe blendshapes (the same features THA4 uses), on features from extract_syntfer.py.

What follows the paper (Sec. 2.3-2.7, Table 1):
  * Blendshape subset: the 25 blendshapes of Table 1 (EMFACS action units via the Ozel ARKit->FACS guide).
  * z-scoring of each blendshape (Eq. 1).
  * Prototype of an emotion = mean of the standardized blendshape vectors of that emotion (Sec. 2.7.2).
  * Prediction = argmax cosine similarity (Eq. 3). No threshold, no other tuning.
  * Baseline = "simple mean-based": mean raw activation of each emotion's Table-1 blendshapes, argmax (Sec. 2.7.1).

Adaptations forced by the data (state these in the report):
  * The paper z-scores per subject. SyntFER images have no subject IDs, so we z-score with the
    training split's global mean/std.
  * The paper has contempt but no neutral; SyntFER has neutral but no contempt. Contempt is dropped.
    Setting "6class" evaluates only the 6 shared emotions (faithful to the paper). Setting "7class" adds a
    neutral prototype built the same way (mean standardized vector of neutral training images); the
    mean-based baseline has no neutral rule and can never predict it.
  * Prototypes / z-score statistics are computed on the training split only (the paper averaged over all
    recordings, which would leak test data here).

For an apples-to-apples comparison the MLP from evaluate.py is re-trained in each setting.

    python evaluation\\evaluate_facs.py results\\syntfer_features.npz --out results\\facs
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: emotion/, tha_mediapipe/
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

# Table 1 of Aldenhoven et al. (2026): blendshapes analysed per emotion (AU in comments).
TABLE1 = {
    "anger": ["browDownLeft", "browDownRight",          # AU4
              "eyeSquintLeft", "eyeSquintRight",        # AU7
              "eyeWideLeft", "eyeWideRight",            # AU5
              "mouthPucker"],                           # AU23
    "disgust": ["browDownLeft", "browDownRight",        # AU4
                "mouthFrownLeft", "mouthFrownRight",    # AU15
                "mouthLowerDownLeft", "mouthLowerDownRight",  # AU16
                "noseSneerLeft", "noseSneerRight"],     # AU9
    "fear": ["browDownLeft", "browDownRight",           # AU4
             "browInnerUp",                             # AU1
             "browOuterUpLeft", "browOuterUpRight",     # AU2
             "eyeSquintLeft", "eyeSquintRight",         # AU7
             "eyeWideLeft", "eyeWideRight",             # AU5
             "jawOpen",                                 # AU26
             "mouthStretchLeft", "mouthStretchRight"],  # AU20
    "happiness": ["cheekSquintLeft", "cheekSquintRight",  # AU6   (paper: "joy")
                  "mouthSmileLeft", "mouthSmileRight"],   # AU12
    "sadness": ["browDownLeft", "browDownRight",        # AU4
                "browInnerUp",                          # AU1
                "mouthFrownLeft", "mouthFrownRight"],   # AU15
    "surprise": ["browInnerUp",                         # AU1
                 "browOuterUpLeft", "browOuterUpRight",  # AU2
                 "eyeWideLeft", "eyeWideRight",          # AU5
                 "jawOpen"],                             # AU26
    # contempt (mouthDimple AU14 + mouthSmile AU12, unilateral) is not in SyntFER and is omitted.
}
TABLE1_UNION = sorted({b for v in TABLE1.values() for b in v})  # the 25 blendshapes of Table 1 minus none


class CosinePrototype:
    """Aldenhoven et al. (2026), Sec. 2.7.2."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, y):
        X = X[:, self.cols]
        self.mean, self.std = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mean) / self.std
        self.classes = numpy.unique(y)
        self.prototypes = numpy.stack([Z[y == c].mean(0) for c in self.classes])
        return self

    def scores(self, X):
        Z = (X[:, self.cols] - self.mean) / self.std
        Zn = Z / (numpy.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        Pn = self.prototypes / numpy.linalg.norm(self.prototypes, axis=1, keepdims=True)
        return Zn @ Pn.T

    def predict(self, X):
        return self.classes[self.scores(X).argmax(1)]


class MeanBaseline:
    """Aldenhoven et al. (2026), Sec. 2.7.1: highest mean activation of the emotion's Table-1 blendshapes."""

    def __init__(self, name_to_col, emotions):
        self.groups = [(emotions.index(e), [name_to_col[b] for b in bs]) for e, bs in TABLE1.items()]

    def fit(self, X, y):
        return self

    def scores(self, X):
        return numpy.stack([X[:, cols].mean(1) for _, cols in self.groups], 1)

    def predict(self, X):
        labels = numpy.array([g[0] for g in self.groups])
        return labels[self.scores(X).argmax(1)]


def make_mlp():
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                                         max_iter=300, random_state=0))


def evaluate(model, X, y, labels):
    p = model.predict(X)
    r = {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
        "recall": [float(v) for v in recall_score(y, p, average=None, labels=labels, zero_division=0)],
        "confusion": confusion_matrix(y, p, labels=labels).tolist(),
    }
    if hasattr(model, "scores") and isinstance(model, CosinePrototype):
        s = model.scores(X)
        r["auc"] = [float(roc_auc_score(y == c, s[:, list(model.classes).index(c)])) for c in labels]
    return r


def ms_per_sample(model, X):
    x = X[:1]
    for _ in range(20):
        model.predict(x)
    t = time.perf_counter()
    for _ in range(300):
        model.predict(x)
    return (time.perf_counter() - t) / 300 * 1000


def plot(results, labels, emotions, path, title):
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(4.3 * len(names), 4.4))
    short = [emotions[i][:4] for i in labels]
    for ax, name in zip(numpy.atleast_1d(axes), names):
        cm = numpy.array(results[name]["confusion"], float)
        cm = cm / numpy.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_title("%s\nacc %.1f%%  F1 %.1f%%" % (name, 100 * results[name]["accuracy"],
                                                  100 * results[name]["macro_f1"]), fontsize=9)
        ax.set_xticks(range(len(labels)), short, fontsize=7)
        ax.set_yticks(range(len(labels)), short, fontsize=7)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, "%.2f" % cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def generator_group(subset):
    """GANmut-F/V edit the same FFHQ faces and fineface/finefaceV2 share a generator, so they are held out together."""
    s = subset.lower()
    if s.startswith("ganmut"):
        return "GANmut (F+V)"
    if s.startswith("fineface"):
        return "FineFace (v1+v2)"
    return subset


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features")
    parser.add_argument("--out", default="results/facs")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = numpy.load(args.features)
    emotions = list(d["emotions"])
    names = list(d["blendshape_names"])
    name_to_col = {n: i for i, n in enumerate(names)}
    missing = [b for b in TABLE1_UNION if b not in name_to_col]
    assert not missing, "blendshapes missing from features: %s" % missing
    union_cols = [name_to_col[b] for b in TABLE1_UNION]

    det = d["detected"]
    X_all, y_all = d["blendshapes"][det], d["labels"][det]
    groups_all = numpy.array([generator_group(s) for s in d["subsets"][det]])
    strata_all = numpy.array(["%s|%d" % (s, l) for s, l in zip(d["subsets"][det], y_all)])

    settings = {
        "6class": [i for i, e in enumerate(emotions) if e != "neutral"],
        "7class": list(range(len(emotions))),
    }
    method_factories = {
        "mean_baseline (paper 2.7.1)": lambda: MeanBaseline(name_to_col, emotions),
        "cosine_prototype (paper 2.7.2)": lambda: CosinePrototype(union_cols),
        "cosine_prototype, all 52 blendshapes": lambda: CosinePrototype(list(range(len(names)))),
        "mlp_blend (52 blendshapes)": make_mlp,
    }

    out = {}
    md = ["# FACS prototype + cosine similarity (Aldenhoven et al., Sensors 2026) on SyntFER", "",
          "Blendshapes from MediaPipe FaceLandmarker (THA4 front end). %d images with a detected face." % det.sum(),
          "Paper Table 1 subset: %d blendshapes: %s." % (len(TABLE1_UNION), ", ".join(TABLE1_UNION)), "",
          "Reference: the paper reports 68.3%% accuracy (7 posed emotions incl. contempt, 31 subjects, ARKit, "
          "per-subject z-scoring); mean baseline 40.2%%.", ""]

    for setting, labels in settings.items():
        keep = numpy.isin(y_all, labels)
        X, y, strata, groups = X_all[keep], y_all[keep], strata_all[keep], groups_all[keep]
        tr, te = train_test_split(numpy.arange(len(y)), test_size=0.2, random_state=0, stratify=strata)
        res = {}
        for mname, make in method_factories.items():
            model = make().fit(X[tr], y[tr])
            r = evaluate(model, X[te], y[te], labels)
            r["ms_per_sample"] = ms_per_sample(model, X[te])
            res[mname] = r
            print("[%s] %-38s acc %.3f  F1 %.3f  %.3f ms" % (setting, mname, r["accuracy"], r["macro_f1"],
                                                           r["ms_per_sample"]))
        # cross-generator: hold out one generator family at a time
        cross = {}
        for g in sorted(set(groups)):
            m = groups == g
            row = {}
            for mname, make in method_factories.items():
                model = make().fit(X[~m], y[~m])
                row[mname] = evaluate(model, X[m], y[m], labels)
            cross[g] = row
            print("[%s] held-out %-18s " % (setting, g)
                  + "  ".join("%s %.3f" % (k.split(" ")[0], v["macro_f1"]) for k, v in row.items()))
        out[setting] = {"random_split": res, "cross_generator": cross}

        title = {"6class": "6 emotions (neutral excluded, as in the paper; contempt not in SyntFER)",
                 "7class": "7 classes (neutral added as an extra prototype)"}[setting]
        md += ["## %s" % title, "",
               "Random split: train %d / test %d (stratified by subset x emotion)." % (len(tr), len(te)), "",
               "| method | accuracy | macro-F1 | ms/sample | " + " | ".join("recall " + emotions[i] for i in labels) + " |",
               "|---" * (4 + len(labels)) + "|"]
        for mname, r in res.items():
            md.append("| %s | %.1f%% | %.1f%% | %.3f | %s |" % (
                mname, 100 * r["accuracy"], 100 * r["macro_f1"], r["ms_per_sample"],
                " | ".join("%.0f%%" % (100 * v) for v in r["recall"])))
        auc = res["cosine_prototype (paper 2.7.2)"]["auc"]
        md += ["", "Cosine prototype one-vs-rest AUC: " + ", ".join(
            "%s %.2f" % (emotions[i], a) for i, a in zip(labels, auc)), ""]
        png = "confusion_%s.png" % setting
        plot(res, labels, emotions, os.path.join(args.out, png), title)
        md += ["![%s](%s)" % (setting, png), "",
               "Cross-generator (train on the other generator families, test on the held-out one), macro-F1:", "",
               "| held-out | " + " | ".join(method_factories) + " |", "|---" * (1 + len(method_factories)) + "|"]
        for g, row in cross.items():
            md.append("| %s | %s |" % (g, " | ".join("%.1f%%" % (100 * row[m]["macro_f1"]) for m in method_factories)))
        md.append("")

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Wrote", os.path.join(args.out, "report.md"))


if __name__ == "__main__":
    main()
