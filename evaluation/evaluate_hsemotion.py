"""Zero-shot evaluation of HSEmotion (Savchenko, AffectNet-trained EfficientNet; Apache-2.0) on the same
SyntFER images / test splits used by evaluate.py and evaluate_facs.py, and a combined comparison report.

Models (ONNX, from github.com/HSE-asavchenko/face-emotion-recognition, run with onnxruntime DirectML):
  enet_b2_7            7 classes = exactly SyntFER's classes, 260x260 input
  enet_b0_8_best_vgaf  8 classes (incl. contempt, which is ignored: argmax over the other 7), 224x224 input
Preprocessing is the one in the hsemotion-onnx package: RGB, resize, /255, ImageNet mean/std.
The SyntFER images are already face crops, so the whole image is used as the face.
Only images where MediaPipe found a face are used, so every method sees the same images.

    python evaluation\\evaluate_hsemotion.py results\\syntfer_features.npz datasets\\SyntFER\\images
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: emotion/, tha_mediapipe/
import onnxruntime  # noqa: F401  (import before anything that may load other MSVC runtimes)

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

C7 = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
C8 = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
A7 = ["neutral", "happiness", "sadness", "surprise", "fear", "disgust", "anger"]
# name: (input size, emotion classes). *_va_mtl models output 8 emotion logits + valence + arousal (EmotiEffLib).
MODELS = {
    "enet_b2_7": (260, C7),
    "enet_b0_8_best_vgaf": (224, C8),
    "enet_b2_8": (260, C8),
    "enet_b0_8_va_mtl": (224, C8),
    "mbf_va_mtl": (112, C8),
    "mobilevit_va_mtl": (224, C8),
    # recent PyTorch FER models exported by export_torch_fer.py (AffectNet-7 class order)
    "posterv2_affectnet7": (224, A7),
    "ddamfnpp_affectnet7": (112, A7),
}
IMAGENET = (numpy.array([0.485, 0.456, 0.406], numpy.float32), numpy.array([0.229, 0.224, 0.225], numpy.float32))
HALF = (numpy.array([0.5, 0.5, 0.5], numpy.float32), numpy.array([0.5, 0.5, 0.5], numpy.float32))


LABELS = {"posterv2_affectnet7": "POSTER V2 (Mao et al. 2023)", "ddamfnpp_affectnet7": "DDAMFN++ (Zhang et al. 2023)"}


def label_of(name):
    return LABELS.get(name, "HSEmotion " + name)


def norm_of(name):
    return HALF if name.startswith("mbf_") else IMAGENET


def make_session(path):
    options = onnxruntime.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    return onnxruntime.InferenceSession(path, options, providers=["DmlExecutionProvider", "CPUExecutionProvider"])


def load(path, size, norm=IMAGENET):
    bgr = cv2.imdecode(numpy.fromfile(path, numpy.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = cv2.resize(rgb, (size, size)).astype(numpy.float32) / 255.0
    return ((x - norm[0]) / norm[1]).transpose(2, 0, 1)


def run_model(name, model_dir, paths, batch=64):
    size, _ = MODELS[name]
    sess = make_session(os.path.join(model_dir, name + ".onnx"))
    inp = sess.get_inputs()[0].name
    logits = []
    t0 = time.time()
    with ThreadPoolExecutor(8) as pool:
        for s in range(0, len(paths), batch):
            x = numpy.stack(list(pool.map(lambda p: load(p, size, norm_of(name)), paths[s:s + batch])))
            logits.append(sess.run(None, {inp: x})[0])
            if (s // batch) % 200 == 0:
                done = s + len(x)
                print("  %s %d/%d (%.0f img/s)" % (name, done, len(paths), done / (time.time() - t0)), flush=True)
    return numpy.concatenate(logits)


def scores_metrics(y, p, labels):
    return {"accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
            "recall": [float(v) for v in recall_score(y, p, average=None, labels=labels, zero_division=0)]}


def generator_group(subset):
    s = subset.lower()
    if s.startswith("ganmut"):
        return "GANmut (F+V)"
    if s.startswith("fineface"):
        return "FineFace (v1+v2)"
    return subset


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features")
    parser.add_argument("image_root")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--out", default="results/hsemotion")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in [n for n in MODELS if not os.path.exists(os.path.join(args.model_dir, n + ".onnx"))]:
        print("skipping %s (no %s.onnx in %s)" % (name, name, args.model_dir))
        del MODELS[name]

    d = numpy.load(args.features)
    emotions = list(d["emotions"])
    det = d["detected"]
    paths = [os.path.join(args.image_root, p) for p in d["paths"][det]]
    y = d["labels"][det]
    subsets = d["subsets"][det]
    groups = numpy.array([generator_group(s) for s in subsets])
    strata = numpy.array(["%s|%d" % (s, l) for s, l in zip(subsets, y)])

    # ---- logits for every detected image (cached) ----
    logits = {}
    for name in MODELS:
        cache = os.path.join(args.out, "logits_%s.npy" % name)
        if os.path.exists(cache):
            logits[name] = numpy.load(cache)
        else:
            logits[name] = run_model(name, args.model_dir, paths)
            numpy.save(cache, logits[name])

    # ---- realtime speed: one face per call, as in the webcam app ----
    speed = {}
    for name, (size, _) in MODELS.items():
        sess = make_session(os.path.join(args.model_dir, name + ".onnx"))
        x = load(paths[0], size, norm_of(name))[None]
        for _ in range(10):
            sess.run(None, {sess.get_inputs()[0].name: x})
        t = time.perf_counter()
        for _ in range(100):
            sess.run(None, {sess.get_inputs()[0].name: x})
        speed[name] = (time.perf_counter() - t) / 100 * 1000

    # ---- the same test splits as evaluate_facs.py (and evaluate.py for 7 classes) ----
    settings = {"6class": [i for i, e in enumerate(emotions) if e != "neutral"], "7class": list(range(len(emotions)))}
    results = {}
    for setting, labels in settings.items():
        keep = numpy.where(numpy.isin(y, labels))[0]
        _, te = train_test_split(numpy.arange(len(keep)), test_size=0.2, random_state=0, stratify=strata[keep])
        test_idx = keep[te]
        results[setting] = {}
        for name, (_, classes) in MODELS.items():
            # restrict the argmax to the classes of this setting (drops contempt, and neutral in 6class)
            cols = [classes.index(emotions[i]) for i in labels]  # also drops valence/arousal of *_mtl
            pred_of = lambda idx: numpy.array(labels)[logits[name][idx][:, cols].argmax(1)]  # noqa: E731
            r = scores_metrics(y[test_idx], pred_of(test_idx), labels)
            r["ms_per_face"] = speed[name]
            r["by_generator"] = {}
            for g in sorted(set(groups)):
                gi = keep[groups[keep] == g]
                r["by_generator"][g] = scores_metrics(y[gi], pred_of(gi), labels)
            results[setting][name] = r
            print("[%s] %-20s acc %.3f  F1 %.3f  %.1f ms/face" % (setting, name, r["accuracy"], r["macro_f1"],
                                                                 speed[name]))
            print("        " + "  ".join("%s %.3f" % (g, v["macro_f1"]) for g, v in r["by_generator"].items()))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)

    # ---- combined comparison with the blendshape methods ----
    facs_path = os.path.join(os.path.dirname(args.out), "facs", "results.json")
    base_path = os.path.join(os.path.dirname(args.out), "syntfer", "results.json")
    facs = json.load(open(facs_path)) if os.path.exists(facs_path) else {}
    base = json.load(open(base_path)) if os.path.exists(base_path) else {}

    md = ["# Emotion extraction on SyntFER: all methods", "",
          "Same images (MediaPipe found a face) and same 80/20 test split for every method. Blendshape methods are "
          "trained on the 80%; the face-image models are used zero-shot (pretrained on AffectNet, never see SyntFER).", ""]
    for setting, labels in settings.items():
        title = {"6class": "6 emotions (no neutral, as in Aldenhoven et al. 2026)", "7class": "7 classes (with neutral)"}
        md += ["## " + title[setting], "",
               "| method | input | accuracy | macro-F1 | ms/sample | " + " | ".join("recall " + emotions[i] for i in labels) + " |",
               "|---" * (5 + len(labels)) + "|"]
        rows = []
        if setting == "7class" and "random_split" in base and "tha_rules" in base["random_split"]:
            r = base["random_split"]["tha_rules"]
            rows.append(("THA4 rules (original converter)", "blendshapes", r, r["ms_per_sample"], r["recall_per_class"]))
        for mname, r in facs.get(setting, {}).get("random_split", {}).items():
            rows.append((mname, "blendshapes", r, r["ms_per_sample"], r["recall"]))
        for name, r in results[setting].items():
            rows.append(("%s (zero-shot)" % label_of(name), "face image", r, r["ms_per_face"], r["recall"]))
        for mname, inp, r, ms, rec in rows:
            md.append("| %s | %s | %.1f%% | %.1f%% | %.3f | %s |" % (
                mname, inp, 100 * r["accuracy"], 100 * r["macro_f1"], ms, " | ".join("%.0f%%" % (100 * v) for v in rec)))
        md += ["", "Unseen-generator macro-F1 (blendshape methods: trained on the other generator families; "
               "face-image models: zero-shot on that family):", ""]
        gens = sorted(next(iter(results[setting].values()))["by_generator"])
        md += ["| method | " + " | ".join(gens) + " |", "|---" * (1 + len(gens)) + "|"]
        cross = facs.get(setting, {}).get("cross_generator", {})
        for mname in facs.get(setting, {}).get("random_split", {}):
            if all(g in cross for g in gens):
                md.append("| %s | %s |" % (mname, " | ".join("%.1f%%" % (100 * cross[g][mname]["macro_f1"]) for g in gens)))
        for name, r in results[setting].items():
            md.append("| %s | %s |" % (label_of(name), " | ".join("%.1f%%" % (100 * r["by_generator"][g]["macro_f1"])
                                                              for g in gens)))
        md.append("")
    path = os.path.join(os.path.dirname(args.out), "comparison.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Wrote", path)


if __name__ == "__main__":
    main()
