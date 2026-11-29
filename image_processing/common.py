"""Shared code for the image-processing experiments (step0 ... step4).

Everything a step needs that is not an image operation lives here, so that each step file only contains its own
image processing and the list of conditions it compares:

    1. Data      load the RAVDESS frames + face crops cached by evaluation/extract_ravdess.py
    2. Model     run the chosen model (enet_b0_8_va_mtl) on transformed crops, with a cache on disk
    3. Metrics   clip / frame macro-F1, per-class recall, paired bootstrap of the difference between two conditions
    4. Report    write a markdown table + json to image_processing/results/

How a face crop reaches the model in every step (same as evaluation/evaluate_ravdess.py):

    stored crop (320x320, 1.6 x landmark box, JPEG on disk)
        -> transform(crop)                  <- the image processing being tested (identity for the baseline)
        -> centre crop to 1.25 x landmark box (emotion.face_crop.recrop)
        -> resize to 224x224 with INTER_AREA, ImageNet normalisation, model
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)  # so that `emotion` and `evaluation` can be imported

import onnxruntime  # noqa: E402,F401  (load ONNX Runtime before cv2 on Windows, see emotion/recognizer.py)

import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Callable, Dict, List, Optional, Tuple  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from emotion.face_crop import recrop  # noqa: E402
from emotion.recognizer import EMOTIONS, EmotionRecognizer  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------------------------------------------
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "results", "ravdess")  # output of evaluation/extract_ravdess.py
DEFAULT_VIDEO_DIR = os.path.join(REPO_ROOT, "datasets", "RAVDESS")  # Actor_01 ... Actor_24 (step 1 only)
FACE_LANDMARKER = os.path.join(REPO_ROOT, "models", "face_landmarker_v2_with_blendshapes.task")
RESULTS_DIR = os.path.join(HERE, "results")  # reports (kept in git)
CACHE_DIR = os.path.join(HERE, "cache")  # model outputs (ignored by git, safe to delete)

MODEL_CROP_SCALE = 1.25  # crop side / landmark box side, as in the webcam app
N_CLASSES = len(EMOTIONS)  # anger, disgust, fear, happiness, neutral, sadness, surprise

# An image operation used by the steps: (RGB uint8 stored crop, frame index) -> RGB uint8 image of the same size.
# The frame index is there for operations that must be random but reproducible (noise, random tilt direction).
Transform = Callable[[np.ndarray, int], np.ndarray]


def identity(crop: np.ndarray, index: int) -> np.ndarray:
    return crop


# ----------------------------------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class FrameTable:
    """The labels a set of frames is scored against. Arrays named clip_* are indexed by clip id."""
    clip: np.ndarray  # (n_frames,) clip id of every frame
    label: np.ndarray  # (n_frames,) true emotion index of every frame (= the emotion of its clip)
    clip_actor: np.ndarray  # (n_clips,) actor 1..24
    clip_intensity: np.ndarray  # (n_clips,) 1 = normal, 2 = strong

    def __len__(self):
        return len(self.clip)


@dataclass
class RavdessFrames(FrameTable):
    """RAVDESS frames with a detected face, calm clips removed (no calm class in the model)."""
    crop_files: np.ndarray  # (n_frames,) absolute path of each stored crop
    t: np.ndarray  # (n_frames,) seconds from the start of the clip
    euler: np.ndarray  # (n_frames, 3) head rotation from MediaPipe (degrees)
    stored_scale: float  # scale of the stored crops (1.6)
    tag: str  # identifies this frame subset in cache file names, e.g. "every3"

    def load_crop(self, i: int) -> np.ndarray:
        """Stored crop of frame i as RGB uint8."""
        data = np.fromfile(self.crop_files[i], np.uint8)  # np.fromfile + imdecode also works with non-ASCII paths
        return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def load_ravdess(data_dir: str = DEFAULT_DATA_DIR, every: int = 1) -> RavdessFrames:
    """Load the frame table written by evaluation/extract_ravdess.py.

    every: keep every n-th frame (1 = all 15 fps frames, 3 = 5 fps). Clip-level scores average all frames of a clip,
    so sub-sampling changes them little and makes the slower experiments 3x faster.
    """
    npz_path = os.path.join(data_dir, "ravdess_frames.npz")
    if not os.path.exists(npz_path):
        sys.exit("Not found: %s\nRun first:  python evaluation/extract_ravdess.py datasets/RAVDESS results/ravdess"
                 % npz_path)
    d = np.load(npz_path)
    clip_label = np.array([EMOTIONS.index(e) if e in EMOTIONS else -1 for e in d["clip_emotion"]])
    keep = d["detected"] & (clip_label[d["clip"]] >= 0)  # face found and not a calm clip
    rows = np.where(keep)[0][::every]
    crops_root = os.path.join(data_dir, "crops")
    return RavdessFrames(
        clip=d["clip"][rows],
        label=clip_label[d["clip"][rows]],
        clip_actor=d["clip_actor"],
        clip_intensity=d["clip_intensity"],
        crop_files=np.array([os.path.join(crops_root, str(rel)) for rel in d["crop"][rows]]),
        t=d["t"][rows],
        euler=d["euler"][rows],
        stored_scale=float(d["crop_scale"]),
        tag="every%d" % every,
    )


def to_model_view(stored_crop: np.ndarray, stored_scale: float) -> np.ndarray:
    """Cut the 1.25x crop the model sees out of the centre of a stored 1.6x crop."""
    return recrop(stored_crop, stored_scale, MODEL_CROP_SCALE)


# ----------------------------------------------------------------------------------------------------------------
# 2. Model
# ----------------------------------------------------------------------------------------------------------------
def load_model() -> EmotionRecognizer:
    model = EmotionRecognizer()
    print("model: enet_b0_8_va_mtl on", model.providers()[0])
    return model


def predict_images(model: EmotionRecognizer, images: List[np.ndarray], batch: int = 64) -> np.ndarray:
    """Emotion probabilities (n, 7) for a list of RGB face images (any size; the model resizes to 224)."""
    out = [model.predict(images[s:s + batch])[0] for s in range(0, len(images), batch)]
    return np.concatenate(out) if out else np.zeros((0, N_CLASSES), np.float32)


def predict_condition(frames: RavdessFrames, model: EmotionRecognizer, name: str, transform: Transform = identity,
                      batch: int = 64, workers: int = 8) -> np.ndarray:
    """Probabilities (n_frames, 7) when `transform` is applied to every stored crop before the model.

    Cached in image_processing/cache/<name>_<tag>.npy: a condition with the same name is never run twice, so
    use a new name whenever you change a transform's parameters (or delete the cache file).
    """
    cache_file = os.path.join(CACHE_DIR, "%s_%s.npy" % (name, frames.tag))
    if os.path.exists(cache_file):
        return np.load(cache_file)

    def prepare(i: int) -> np.ndarray:
        crop = transform(frames.load_crop(i), i)
        return to_model_view(crop, frames.stored_scale)

    start = time.time()
    probs = []
    # threads only prepare images (cv2 releases the GIL); the model runs in this thread
    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(frames), batch):
            images = list(pool.map(prepare, range(s, min(s + batch, len(frames)))))
            probs.append(model.predict(images)[0])
    probs = np.concatenate(probs)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(cache_file, probs)
    print("  %-34s %d frames in %.0f s" % (name, len(frames), time.time() - start), flush=True)
    return probs


# ----------------------------------------------------------------------------------------------------------------
# 3. Metrics
# ----------------------------------------------------------------------------------------------------------------
def confusion(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Confusion matrix, rows = true class, columns = predicted class."""
    return np.bincount(y * N_CLASSES + p, minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """Mean F1 over the 7 classes (a class never predicted and never present counts as 0, like sklearn)."""
    cm = confusion(y, p)
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(0), 1)
    recall = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)
    return float(f1.mean())


def recall_per_class(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    cm = confusion(y, p)
    return np.diag(cm) / np.maximum(cm.sum(1), 1)


@dataclass
class ClipPredictions:
    clips: np.ndarray  # clip ids
    label: np.ndarray  # true emotion per clip
    pred: np.ndarray  # predicted emotion per clip (argmax of the mean frame probability)
    actor: np.ndarray
    intensity: np.ndarray


def clip_predictions(table: FrameTable, probs: np.ndarray) -> ClipPredictions:
    """One prediction per clip: average the frame probabilities of the clip (standard for RAVDESS)."""
    clips, inverse = np.unique(table.clip, return_inverse=True)
    summed = np.zeros((len(clips), N_CLASSES))
    np.add.at(summed, inverse, probs)
    first_frame = np.unique(inverse, return_index=True)[1]
    return ClipPredictions(clips, table.label[first_frame], summed.argmax(1), table.clip_actor[clips],
                           table.clip_intensity[clips])


def summarize(table: FrameTable, probs: np.ndarray) -> Dict:
    """The scores reported for one condition."""
    c = clip_predictions(table, probs)
    normal = c.intensity == 1
    return {
        "clip_macro_f1": macro_f1(c.label, c.pred),
        "clip_accuracy": float((c.label == c.pred).mean()),
        "frame_macro_f1": macro_f1(table.label, probs.argmax(1)),
        "clip_recall": recall_per_class(c.label, c.pred).tolist(),
        "clip_recall_normal_intensity": recall_per_class(c.label[normal], c.pred[normal]).tolist(),
        "n_frames": int(len(table)),
        "n_clips": int(len(c.clips)),
    }


def paired_bootstrap(table: FrameTable, probs_ref: np.ndarray, probs_new: np.ndarray, n_boot: int = 1000,
                     seed: int = 0) -> Tuple[float, float, float]:
    """Clip macro-F1 difference (new - ref) with a 95% CI from resampling actors.

    Both conditions are scored on the SAME resampled actors in every round, so differences between actors cancel
    out. This CI is much narrower than comparing the two separate CIs, and it is the right test for "did this
    image operation change the result?". The difference is significant when the CI does not contain 0.
    """
    ref, new = clip_predictions(table, probs_ref), clip_predictions(table, probs_new)
    clips_of_actor = {a: np.where(ref.actor == a)[0] for a in np.unique(ref.actor)}
    actors = list(clips_of_actor)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        sample = np.concatenate([clips_of_actor[a] for a in rng.choice(actors, len(actors))])
        deltas.append(macro_f1(new.label[sample], new.pred[sample]) - macro_f1(ref.label[sample], ref.pred[sample]))
    delta = macro_f1(new.label, new.pred) - macro_f1(ref.label, ref.pred)
    return delta, float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


# ----------------------------------------------------------------------------------------------------------------
# 4. Report
# ----------------------------------------------------------------------------------------------------------------
def pct(x: float) -> str:
    return "%.1f%%" % (100 * x)


def delta_text(delta: float, lo: float, hi: float) -> str:
    """'+1.2 [+0.3, +2.1] *' (percentage points; * = CI excludes 0)."""
    star = " *" if lo > 0 or hi < 0 else ""
    return "%+.1f [%+.1f, %+.1f]%s" % (100 * delta, 100 * lo, 100 * hi, star)


@dataclass
class Comparison:
    """One row of a report: `name` compared against `reference` (both keys of the probs dict)."""
    name: str
    reference: Optional[str] = None  # None = no difference column (e.g. the reference itself)
    note: str = ""


def comparison_report(table: FrameTable, probs: Dict[str, np.ndarray], rows: List[Comparison]) -> Tuple[List[str], Dict]:
    """Markdown lines + json-ready dict for a list of comparisons."""
    lines = ["| condition | clip F1 | frame F1 | vs | Δ clip F1 (pp) [95% CI] | Δ frame F1 (pp) | note |",
             "|---|---|---|---|---|---|---|"]
    data = {}
    for row in rows:
        s = summarize(table, probs[row.name])
        entry = {"summary": s, "reference": row.reference}
        vs, delta, delta_frame = "–", "–", "–"
        if row.reference is not None:
            d, lo, hi = paired_bootstrap(table, probs[row.reference], probs[row.name])
            frame_d = s["frame_macro_f1"] - summarize(table, probs[row.reference])["frame_macro_f1"]
            vs, delta, delta_frame = row.reference, delta_text(d, lo, hi), "%+.1f" % (100 * frame_d)
            entry.update(delta_clip_f1=d, delta_ci95=[lo, hi], delta_frame_f1=frame_d)
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            row.name, pct(s["clip_macro_f1"]), pct(s["frame_macro_f1"]), vs, delta, delta_frame, row.note))
        data[row.name if row.reference is None else "%s vs %s" % (row.name, row.reference)] = entry
    return lines, data


def recall_table(table: FrameTable, probs: Dict[str, np.ndarray], names: List[str]) -> List[str]:
    """Clip-level recall per class (where the gains and losses are)."""
    lines = ["| condition | " + " | ".join(EMOTIONS) + " |", "|---" * (N_CLASSES + 1) + "|"]
    for name in names:
        recall = summarize(table, probs[name])["clip_recall"]
        lines.append("| %s | %s |" % (name, " | ".join("%.0f%%" % (100 * r) for r in recall)))
    return lines


def write_report(step: str, title: str, intro: List[str], sections: List[Tuple[str, List[str]]], data: Dict):
    """Write results/<step>.md and results/<step>.json."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    md = ["# " + title, ""] + intro + [""]
    for heading, lines in sections:
        md += ["## " + heading, ""] + lines + [""]
    md += ["pp = percentage points. Δ CI = paired bootstrap over actors (1000 rounds); "
           "* = the CI excludes 0 (significant difference)."]
    md_path = os.path.join(RESULTS_DIR, step + ".md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(RESULTS_DIR, step + ".json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print("\n".join(md))
    print("\nWrote", md_path)


def save_example_grid(path: str, rows: List[List[Tuple[str, np.ndarray]]], tile: int = 200):
    """Save a grid of labelled RGB images (one list per row) to show what an operation does."""
    def labelled(text: str, rgb: np.ndarray) -> np.ndarray:
        img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (tile, tile), interpolation=cv2.INTER_AREA)
        bar = np.full((24, tile, 3), 255, np.uint8)
        cv2.putText(bar, text[:28], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack([bar, img])

    width = max(len(r) for r in rows)
    blank = np.full((tile + 24, tile, 3), 255, np.uint8)
    grid = [np.hstack([labelled(t, im) for t, im in r] + [blank] * (width - len(r))) for r in rows]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.vstack(grid))
    print("Wrote", path)
