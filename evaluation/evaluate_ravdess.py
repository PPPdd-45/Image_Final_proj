"""Evaluate every emotion method on RAVDESS video, as it would run on a webcam stream.

Input: results/ravdess/ravdess_frames.npz + crops from extract_ravdess.py (15 fps, MediaPipe VIDEO mode).
Classes: RAVDESS neutral, happy, sad, angry, fearful, disgust, surprised (7, same as SyntFER); "calm" clips are left
out (no such class in the models).

Methods
  face-image models   HSEmotion / POSTER V2 / DDAMFN++ ONNX models, zero-shot (trained on AffectNet), on the face
                      crop cut from the landmarks (same crop code as the webcam app), --scale x landmark box.
  blendshape methods  trained on SyntFER (cross-dataset, like the face models never see RAVDESS):
                      THA4 rules, FACS cosine prototype (Aldenhoven et al. 2026), MLP on 52 blendshapes;
                      plus the MLP trained on RAVDESS itself, actor-independent 6-fold CV (in-domain reference).

Metrics
  clip      mean of the per-frame scores over a clip -> one label per clip (standard for RAVDESS); accuracy,
            macro-F1 with a 95% bootstrap CI over actors (actors resampled with replacement), recall per class,
            accuracy for normal vs strong intensity.
  frame     every frame is a prediction (what the avatar shows), labelled with its clip's emotion; all frames and
            frames after the first second (RAVDESS clips start near neutral).
  webcam    exponential moving average of the per-frame scores (--ema, per 15 fps frame): frame macro-F1 and label
            switches per second (raw vs EMA), i.e. how much the avatar would flicker.

    python evaluation\\evaluate_ravdess.py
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score  # noqa: E402

from evaluate import ThaRules  # noqa: E402
from evaluate_facs import TABLE1_UNION, CosinePrototype, make_mlp  # noqa: E402
from evaluate_hsemotion import MODELS, label_of, make_session, norm_of  # noqa: E402
from emotion.face_crop import recrop  # noqa: E402

EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]


# ----------------------------- per-frame scores -----------------------------
def face_model_scores(name, d, crops_root, frames, scale, model_dir, cache_dir, batch=64):
    """softmax over the 7 EMOTIONS (contempt / valence / arousal outputs dropped), shape (len(frames), 7)."""
    cache = os.path.join(cache_dir, "logits_%s_s%.2f.npy" % (name, scale))
    size, classes = MODELS[name]
    if os.path.exists(cache):
        logits = numpy.load(cache)
    else:
        mean, std = norm_of(name)
        stored = float(d["crop_scale"])

        def load(rel):
            bgr = cv2.imdecode(numpy.fromfile(os.path.join(crops_root, rel), numpy.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(recrop(bgr, stored, scale), cv2.COLOR_BGR2RGB)
            x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(numpy.float32) / 255.0
            return ((x - mean) / std).transpose(2, 0, 1)

        sess = make_session(os.path.join(model_dir, name + ".onnx"))
        inp = sess.get_inputs()[0].name
        rels = d["crop"][frames]
        out, t0 = [], time.time()
        with ThreadPoolExecutor(8) as pool:
            for s in range(0, len(rels), batch):
                x = numpy.stack(list(pool.map(load, rels[s:s + batch])))
                out.append(sess.run(None, {inp: x})[0])
        logits = numpy.concatenate(out)
        numpy.save(cache, logits)
        print("  %s: %d frames in %.0f s" % (name, len(rels), time.time() - t0), flush=True)
    z = logits[:, [classes.index(e) for e in EMOTIONS]]
    z = numpy.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def one_hot(pred, k=len(EMOTIONS)):
    return numpy.eye(k, dtype=numpy.float32)[pred]


def blendshape_methods(syntfer, X_bs, X_tha, y_frames, actor_frames, names_ok):
    """{method: (scores (n,7), description)} for the blendshape route."""
    s = numpy.load(syntfer)
    assert list(s["emotions"]) == EMOTIONS
    assert list(s["blendshape_names"]) == names_ok
    det = s["detected"]
    Xs, Ts, ys = s["blendshapes"][det], s["tha_pose"][det], s["labels"][det]
    name_to_col = {n: i for i, n in enumerate(names_ok)}
    out = {}

    rules = ThaRules(list(s["tha_pose_names"]), EMOTIONS).fit(Ts, ys)
    out["THA4 rules (threshold tuned on SyntFER)"] = one_hot(rules.predict(X_tha))
    cos = CosinePrototype([name_to_col[b] for b in TABLE1_UNION]).fit(Xs, ys)
    out["FACS cosine prototype (Table-1 blendshapes, SyntFER prototypes)"] = cos.scores(X_bs)
    cos52 = CosinePrototype(list(range(len(names_ok)))).fit(Xs, ys)
    out["FACS cosine prototype (52 blendshapes, SyntFER prototypes)"] = cos52.scores(X_bs)
    mlp = make_mlp().fit(Xs, ys)
    out["MLP on 52 blendshapes (trained on SyntFER)"] = mlp.predict_proba(X_bs)

    # in-domain reference: trained on RAVDESS frames of other actors (6 folds of 4 actors)
    p = numpy.zeros((len(X_bs), len(EMOTIONS)), numpy.float32)
    actors = numpy.unique(actor_frames)
    for fold in numpy.array_split(actors, 6):
        te = numpy.isin(actor_frames, fold)
        m = make_mlp().fit(X_bs[~te], y_frames[~te])
        p[numpy.ix_(te, m.classes_)] = m.predict_proba(X_bs[te])
    out["MLP on 52 blendshapes (RAVDESS, actor-independent 6-fold CV)"] = p
    return out


# ----------------------------- metrics -----------------------------
def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", labels=range(len(EMOTIONS)), zero_division=0))


def ema_by_clip(scores, clip, alpha):
    out = numpy.empty_like(scores)
    for i in range(len(scores)):
        if i == 0 or clip[i] != clip[i - 1]:
            out[i] = scores[i]
        else:
            out[i] = alpha * scores[i] + (1 - alpha) * out[i - 1]
    return out


def switches_per_second(pred, clip, t):
    n, dur = 0, 0.0
    for c in numpy.unique(clip):
        idx = numpy.where(clip == c)[0]
        n += int((numpy.diff(pred[idx]) != 0).sum())
        dur += float(t[idx[-1]] - t[idx[0]])
    return n / dur


def evaluate(scores, fr_clip, fr_t, y_frame, clip_y, clip_actor, clip_intensity, alpha, rng):
    clips = numpy.unique(fr_clip)
    clip_scores = numpy.stack([scores[fr_clip == c].mean(0) for c in clips])
    yc, pc = clip_y[clips], clip_scores.argmax(1)
    actors = clip_actor[clips]
    by_actor = {a: numpy.where(actors == a)[0] for a in numpy.unique(actors)}
    keys = list(by_actor)
    boot = []
    for _ in range(1000):
        idx = numpy.concatenate([by_actor[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        boot.append(macro_f1(yc[idx], pc[idx]))
    inten = clip_intensity[clips]
    pf = scores.argmax(1)
    late = fr_t >= 1.0
    smooth = ema_by_clip(scores, fr_clip, alpha)
    ps = smooth.argmax(1)
    return {
        "clip": {"accuracy": float(accuracy_score(yc, pc)), "macro_f1": macro_f1(yc, pc),
                 "macro_f1_ci95": [float(numpy.percentile(boot, 2.5)), float(numpy.percentile(boot, 97.5))],
                 "recall": [float(v) for v in recall_score(yc, pc, labels=range(len(EMOTIONS)), average=None,
                                                           zero_division=0)],
                 "accuracy_normal": float(accuracy_score(yc[inten == 1], pc[inten == 1])),
                 "accuracy_strong": float(accuracy_score(yc[inten == 2], pc[inten == 2])),
                 "confusion": confusion_matrix(yc, pc, labels=range(len(EMOTIONS))).tolist()},
        "frame": {"macro_f1_all": macro_f1(y_frame, pf), "macro_f1_after_1s": macro_f1(y_frame[late], pf[late])},
        "webcam": {"macro_f1_ema": macro_f1(y_frame, ps),
                   "switches_per_s_raw": switches_per_second(pf, fr_clip, fr_t),
                   "switches_per_s_ema": switches_per_second(ps, fr_clip, fr_t)},
    }


def plot_confusions(results, path, title):
    n = len(results)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, (name, r) in zip(axes.flat, results.items()):
        cm = numpy.array(r["clip"]["confusion"], float)
        cm = cm / numpy.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(EMOTIONS)):
            for j in range(len(EMOTIONS)):
                ax.text(j, i, "%.0f" % (100 * cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(EMOTIONS)))
        ax.set_xticklabels([e[:4] for e in EMOTIONS], rotation=45, fontsize=7)
        ax.set_yticks(range(len(EMOTIONS)))
        ax.set_yticklabels([e[:4] for e in EMOTIONS], fontsize=7)
        ax.set_title("%s\nclip F1 %.1f%%" % (name[:40], 100 * r["clip"]["macro_f1"]), fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="results/ravdess")
    parser.add_argument("--syntfer", default="results/syntfer_features.npz")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--scale", type=float, default=1.25, help="face crop side / landmark box side")
    parser.add_argument("--scales", type=float, nargs="*", default=[1.0, 1.1, 1.25, 1.4, 1.6],
                        help="crop scales tried for the crop ablation (on the main face model only)")
    parser.add_argument("--ema", type=float, default=0.3, help="EMA weight of the new frame (15 fps)")
    args = parser.parse_args()

    d = numpy.load(os.path.join(args.data, "ravdess_frames.npz"))
    crops_root = os.path.join(args.data, "crops")
    clip_emotion = d["clip_emotion"]
    clip_y = numpy.array([EMOTIONS.index(e) if e in EMOTIONS else -1 for e in clip_emotion])
    keep = d["detected"] & (clip_y[d["clip"]] >= 0)  # detected frames of non-calm clips
    frames = numpy.where(keep)[0]
    fr_clip, fr_t = d["clip"][frames], d["t"][frames]
    y_frame = clip_y[fr_clip]
    fr_actor = d["clip_actor"][fr_clip]
    print("clips %d (%d without calm), frames used %d, detection %.1f%%" % (
        len(clip_y), (clip_y >= 0).sum(), len(frames), 100 * d["detected"].mean()))

    methods = {}
    models = [n for n in MODELS if os.path.exists(os.path.join(args.model_dir, n + ".onnx"))]
    for name in models:
        methods["%s (zero-shot)" % label_of(name)] = face_model_scores(
            name, d, crops_root, frames, args.scale, args.model_dir, args.data)
    methods.update(blendshape_methods(args.syntfer, d["blendshapes"][frames], d["tha_pose"][frames], y_frame,
                                      fr_actor, list(d["blendshape_names"])))

    rng = numpy.random.default_rng(0)
    results = {}
    for name, scores in methods.items():
        results[name] = evaluate(scores, fr_clip, fr_t, y_frame, clip_y, d["clip_actor"], d["clip_intensity"],
                                 args.ema, rng)
        r = results[name]
        print("%-66s clip F1 %.1f%% [%.1f-%.1f]  frame F1 %.1f%%  EMA %.1f%%  switch/s %.2f -> %.2f" % (
            name, 100 * r["clip"]["macro_f1"], 100 * r["clip"]["macro_f1_ci95"][0],
            100 * r["clip"]["macro_f1_ci95"][1], 100 * r["frame"]["macro_f1_all"], 100 * r["webcam"]["macro_f1_ema"],
            r["webcam"]["switches_per_s_raw"], r["webcam"]["switches_per_s_ema"]), flush=True)

    # crop-scale ablation for the main webcam model
    ablation = {}
    main_model = "enet_b0_8_best_vgaf"
    if main_model in models:
        for sc in args.scales:
            sco = face_model_scores(main_model, d, crops_root, frames, sc, args.model_dir, args.data)
            r = evaluate(sco, fr_clip, fr_t, y_frame, clip_y, d["clip_actor"], d["clip_intensity"], args.ema, rng)
            ablation[sc] = {"clip_macro_f1": r["clip"]["macro_f1"], "frame_macro_f1": r["frame"]["macro_f1_all"]}
            print("  crop scale %.2f: clip F1 %.1f%%  frame F1 %.1f%%" % (sc, 100 * ablation[sc]["clip_macro_f1"],
                                                                      100 * ablation[sc]["frame_macro_f1"]))

    with open(os.path.join(args.data, "results.json"), "w") as f:
        json.dump({"results": results, "crop_scale_ablation": ablation, "scale": args.scale, "ema": args.ema}, f,
                  indent=1)
    plot_confusions(results, os.path.join(args.data, "confusion_clip.png"),
                    "RAVDESS clip-level confusion (rows: true, % of row)")

    md = ["# Emotion extraction on RAVDESS video (webcam-like evaluation)", "",
          "RAVDESS speech videos (Livingstone & Russo 2018), 24 actors, 7 classes (calm left out), %d clips, "
          "%d frames at 15 fps with a detected face. Front end = the webcam app's: MediaPipe FaceLandmarker in "
          "VIDEO mode, face crop = %.2f x landmark box. No method was trained on RAVDESS except the last row "
          "(actor-independent CV)." % (len(numpy.unique(fr_clip)), len(frames), args.scale), "",
          "| method | clip acc | clip macro-F1 [95% CI over actors] | normal / strong acc | frame F1 | "
          "frame F1 after 1 s | frame F1 with EMA | label switches/s raw -> EMA |",
          "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        c, f, w = r["clip"], r["frame"], r["webcam"]
        md.append("| %s | %.1f%% | %.1f%% [%.1f, %.1f] | %.0f%% / %.0f%% | %.1f%% | %.1f%% | %.1f%% | %.2f -> %.2f |" % (
            name, 100 * c["accuracy"], 100 * c["macro_f1"], 100 * c["macro_f1_ci95"][0], 100 * c["macro_f1_ci95"][1],
            100 * c["accuracy_normal"], 100 * c["accuracy_strong"], 100 * f["macro_f1_all"],
            100 * f["macro_f1_after_1s"], 100 * w["macro_f1_ema"], w["switches_per_s_raw"], w["switches_per_s_ema"]))
    md += ["", "Clip-level recall per class:", "",
           "| method | " + " | ".join(EMOTIONS) + " |", "|---" * (1 + len(EMOTIONS)) + "|"]
    for name, r in results.items():
        md.append("| %s | %s |" % (name, " | ".join("%.0f%%" % (100 * v) for v in r["clip"]["recall"])))
    if ablation:
        md += ["", "Crop-scale ablation (%s):" % label_of(main_model), "", "| crop scale | clip F1 | frame F1 |",
               "|---|---|---|"]
        md += ["| %.2f | %.1f%% | %.1f%% |" % (sc, 100 * a["clip_macro_f1"], 100 * a["frame_macro_f1"])
               for sc, a in ablation.items()]
    with open(os.path.join(args.data, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Wrote", os.path.join(args.data, "report.md"))


if __name__ == "__main__":
    main()
