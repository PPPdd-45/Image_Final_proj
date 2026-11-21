"""Evaluate emotion-extraction methods on features produced by extract_syntfer.py.

Methods
  tha_rules     THA4's own implicit emotion vocabulary: the MediaPipe -> THA4 pose converter only
                produces happy (smile -> eyebrow_happy), angry (browDown -> eyebrow_angry),
                surprised (eyeWide + browUp) and sad-ish (mouthFrown -> mouth_lowered_corner) channels.
                We read the emotion back from those channels; fear/disgust can never be predicted.
                The single threshold is tuned on the training split.
  logreg_tha    Logistic regression on the 45 THA4 pose parameters (what the avatar actually receives).
  logreg_blend  Logistic regression on the 52 MediaPipe blendshapes.
  mlp_blend     Small MLP on the 52 blendshapes.

    python evaluation\\evaluate.py features.npz --out results_dir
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


# ----------------------------- THA rule method -----------------------------
class ThaRules:
    """Map THA4 pose channels back to emotions. Index order follows EMOTIONS in extract_features."""

    def __init__(self, tha_names, emotions):
        idx = {n: i for i, n in enumerate(tha_names)}

        def pair(g):
            return [idx[g + "_left"], idx[g + "_right"]]

        self.channels = {
            "happiness": (pair("eyebrow_happy"), None),
            "anger": (pair("eyebrow_angry"), None),
            "surprise": (pair("eye_surprised"), pair("eyebrow_raised")),  # min(wide eyes, raised brows)
            "sadness": (pair("mouth_lowered_corner"), None),
        }
        self.emotions = list(emotions)
        self.threshold = 0.3

    def scores(self, X):
        cols, names = [], []
        for name, (a, b) in self.channels.items():
            s = X[:, a].mean(1)
            if b is not None:
                s = numpy.minimum(s, X[:, b].mean(1))
            cols.append(s)
            names.append(name)
        return numpy.stack(cols, 1), names

    def predict(self, X):
        s, names = self.scores(X)
        best = s.argmax(1)
        pred = numpy.array([self.emotions.index(names[b]) for b in best])
        pred[s.max(1) < self.threshold] = self.emotions.index("neutral")
        return pred

    def fit(self, X, y):
        best = (-1, None)
        for t in numpy.linspace(0.05, 0.95, 19):
            self.threshold = t
            f = f1_score(y, self.predict(X), average="macro", labels=range(len(self.emotions)), zero_division=0)
            if f > best[0]:
                best = (f, t)
        self.threshold = best[1]
        return self


def make_methods(tha_names, emotions):
    return {
        "tha_rules": ("tha_pose", lambda: ThaRules(tha_names, emotions)),
        "logreg_tha": ("tha_pose", lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))),
        "logreg_blend": ("blendshapes", lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))),
        "mlp_blend": ("blendshapes", lambda: make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                            max_iter=300, random_state=0))),
    }


def metrics(y, p, k):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=range(k), zero_division=0)),
        "recall_per_class": [float(r) for r in recall_score(y, p, average=None, labels=range(k), zero_division=0)],
        "confusion": confusion_matrix(y, p, labels=range(k)).tolist(),
    }


def per_sample_ms(model, X):
    x = X[:1]
    for _ in range(20):
        model.predict(x)
    n = 300
    t = time.perf_counter()
    for _ in range(n):
        model.predict(x)
    return (time.perf_counter() - t) / n * 1000


def plot_confusions(results, emotions, path):
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.2))
    for ax, name in zip(numpy.atleast_1d(axes), names):
        cm = numpy.array(results[name]["confusion"], float)
        cm = cm / numpy.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_title("%s\nacc %.1f%%  F1 %.1f%%" % (name, 100 * results[name]["accuracy"],
                                                  100 * results[name]["macro_f1"]), fontsize=9)
        ax.set_xticks(range(len(emotions)), [e[:4] for e in emotions], fontsize=7)
        ax.set_yticks(range(len(emotions)), [e[:4] for e in emotions], fontsize=7)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        for i in range(len(emotions)):
            for j in range(len(emotions)):
                ax.text(j, i, "%.2f" % cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features")
    parser.add_argument("--out", default="results/syntfer")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cross-subset", action="store_true",
                        help="also train on all-but-one subset and test on the held-out one")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = numpy.load(args.features)
    emotions = list(d["emotions"])
    k = len(emotions)
    det = d["detected"]
    feats = {"blendshapes": d["blendshapes"][det], "tha_pose": d["tha_pose"][det]}
    y = d["labels"][det]
    subsets = d["subsets"][det]
    methods = make_methods(list(d["tha_pose_names"]), emotions)

    lines = ["# Emotion extraction results", "",
             "Features: `%s`" % args.features, "",
             "Detection rate (MediaPipe found a face): **%.1f%%** (%d / %d images)"
             % (100 * det.mean(), det.sum(), len(det)), ""]
    lines += ["| subset | detected | images |", "|---|---|---|"]
    for s in sorted(set(d["subsets"])):
        m = d["subsets"] == s
        lines.append("| %s | %.1f%% | %d |" % (s, 100 * d["detected"][m].mean(), m.sum()))
    lines.append("")
    lines += ["| emotion | detected | images |", "|---|---|---|"]
    for i, e in enumerate(emotions):
        m = d["labels"] == i
        if m.any():
            lines.append("| %s | %.1f%% | %d |" % (e, 100 * d["detected"][m].mean(), m.sum()))
    lines.append("")

    # ---------------- random stratified split ----------------
    strata = numpy.array(["%s|%d" % (s, l) for s, l in zip(subsets, y)])
    idx_tr, idx_te = train_test_split(numpy.arange(len(y)), test_size=args.test_size, random_state=0, stratify=strata)
    results = {}
    for name, (feat, make) in methods.items():
        X = feats[feat]
        model = make().fit(X[idx_tr], y[idx_tr])
        r = metrics(y[idx_te], model.predict(X[idx_te]), k)
        r["ms_per_sample"] = per_sample_ms(model, X[idx_te])
        if name == "tha_rules":
            r["threshold"] = float(model.threshold)
        results[name] = r
        print("%-13s acc %.3f  macroF1 %.3f  %.3f ms/sample" % (name, r["accuracy"], r["macro_f1"], r["ms_per_sample"]))

    lines += ["## Random split (train %d / test %d, stratified by subset x emotion)" % (len(idx_tr), len(idx_te)), "",
              "| method | features | accuracy | macro-F1 | ms/sample | " + " | ".join("recall " + e for e in emotions) + " |",
              "|---" * (5 + k) + "|"]
    for name, r in results.items():
        lines.append("| %s | %s | %.1f%% | %.1f%% | %.3f | %s |" % (
            name, methods[name][0], 100 * r["accuracy"], 100 * r["macro_f1"], r["ms_per_sample"],
            " | ".join("%.0f%%" % (100 * v) for v in r["recall_per_class"])))
    if "tha_rules" in results:
        lines += ["", "tha_rules threshold (tuned on train): %.2f. It cannot output fear or disgust by design."
                  % results["tha_rules"]["threshold"]]
    plot_confusions(results, emotions, os.path.join(args.out, "confusion_random_split.png"))
    lines += ["", "![confusion](confusion_random_split.png)", ""]

    # ---------------- cross-subset generalization ----------------
    all_results = {"random_split": results}
    uniq = sorted(set(subsets))
    if args.cross_subset and len(uniq) > 1:
        lines += ["## Cross-subset (train on the other subsets, test on the held-out one), macro-F1", "",
                  "| held-out subset | " + " | ".join(methods) + " |", "|---" * (1 + len(methods)) + "|"]
        cross = {}
        for s in uniq:
            te = subsets == s
            row = {}
            for name, (feat, make) in methods.items():
                X = feats[feat]
                model = make().fit(X[~te], y[~te])
                row[name] = metrics(y[te], model.predict(X[te]), k)
            cross[s] = row
            lines.append("| %s | %s |" % (s, " | ".join("%.1f%%" % (100 * row[m]["macro_f1"]) for m in methods)))
            print("held-out %-30s " % s + "  ".join("%s %.3f" % (m, row[m]["macro_f1"]) for m in methods))
        all_results["cross_subset"] = cross

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(all_results, f, indent=1)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote", os.path.join(args.out, "report.md"))


if __name__ == "__main__":
    main()
