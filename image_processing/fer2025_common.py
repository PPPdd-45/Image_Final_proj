"""Shared code for the FER2025 parameter sweeps (fer2025_step0 ... fer2025_step4).

Same idea as steps 0-4 (common.py), but on FER2025 instead of RAVDESS, and every step sweeps ONE parameter at a
time so that the effect of the parameter can be read off a table:

    | parameter | Affected (clean) | Accuracy (clean) | Affected (degraded) | Accuracy (degraded) |

Data
    datasets/FER2025/<Class>.tar (huggingface.co/datasets/linkyle910125/FER2025, WebDataset: X.jpg + X.cls).
    1.59M images is ~7 hours of model time per setting on a laptop CPU, so the sweeps use a fixed random sample
    (default 300 images per class, seed 0) taken from the whole of each tar, stored in
    datasets/FER2025/sample_<n>_per_class.npz by fer2025_step0_baseline.py.
    See evaluation/evaluate_fer2025_sample.py for the caveats of FER2025 (AffectNet leakage, augmented copies).

How an image reaches the model (75x75 face crop, already cropped by the dataset):
    image (75x75 RGB) -> transform(image, index) <- the image processing being tested -> model
    The model (emotion.recognizer) resizes to 224x224 with INTER_AREA, ImageNet normalisation.

Score: accuracy (the sample is balanced, so accuracy = mean recall). Differences against the reference condition
are tested with a paired bootstrap over images (the same resampled images for both conditions).
"""
import common  # noqa: F401  (sets sys.path and loads ONNX Runtime first, see common.py)

import json  # noqa: E402
import os  # noqa: E402
import tarfile  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from typing import Callable, Dict, List, Optional  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from emotion.recognizer import EMOTIONS, EmotionRecognizer  # noqa: E402

DATA_DIR = os.path.join(common.REPO_ROOT, "datasets", "FER2025")
CACHE_DIR = os.path.join(common.CACHE_DIR, "fer2025")
RESULTS_DIR = common.RESULTS_DIR
TARS = {"Angry": "anger", "Disgust": "disgust", "Fear": "fear", "Happy": "happiness", "Neutral": "neutral",
        "Sad": "sadness", "Surprise": "surprise"}
IMAGE_SIZE = 75
DEFAULT_PER_CLASS = int(os.environ.get("FER2025_PER_CLASS", 300))  # env var: use another sample size

Transform = Callable[[np.ndarray, int], np.ndarray]


def identity(rgb: np.ndarray, index: int) -> np.ndarray:
    return rgb


# ----------------------------------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------------------------------
def sample_path(per_class: int) -> str:
    return os.path.join(DATA_DIR, "sample_%d_per_class.npz" % per_class)


def build_sample(per_class: int = DEFAULT_PER_CLASS, seed: int = 0) -> str:
    """Pick `per_class` random .jpg members from every class tar and store them (decoded, RGB) in one .npz.

    The tar is only indexed (headers) and the chosen members are read at their byte offset: nothing is extracted
    to disk, so member names cannot write outside the folder."""
    rng = np.random.default_rng(seed)
    images, labels, names, shapes = [], [], [], []
    for tar_name, emotion in TARS.items():
        path = os.path.join(DATA_DIR, tar_name + ".tar")
        start = time.time()
        with tarfile.open(path, "r:") as tar:
            members = [m for m in tar if m.isfile() and m.name.lower().rsplit(".", 1)[-1] in ("jpg", "jpeg", "png")]
        chosen = sorted(rng.choice(len(members), per_class, replace=False))
        with open(path, "rb") as f:
            for k in chosen:
                m = members[k]
                f.seek(m.offset_data)
                bgr = cv2.imdecode(np.frombuffer(f.read(m.size), np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                shapes.append(bgr.shape[:2])
                if bgr.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
                    bgr = cv2.resize(bgr, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
                images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                labels.append(EMOTIONS.index(emotion))
                names.append("%s.tar/%s" % (tar_name, m.name))
        print("%-9s %7d images in the tar, %d sampled (%.0f s)" % (tar_name, len(members), per_class,
                                                                    time.time() - start), flush=True)
    out = sample_path(per_class)
    np.savez_compressed(out, images=np.stack(images), labels=np.array(labels), names=np.array(names),
                        original_shapes=np.array(shapes))
    print("Wrote", out)
    return out


class Sample:
    """The fixed FER2025 sample: images (n, 75, 75, 3) RGB uint8, labels (n,) index in EMOTIONS."""

    def __init__(self, per_class: int = DEFAULT_PER_CLASS):
        path = sample_path(per_class)
        if not os.path.exists(path):
            raise SystemExit("Not found: %s\nRun first:  python image_processing/fer2025_step0_baseline.py" % path)
        d = np.load(path)
        self.images, self.labels, self.names = d["images"], d["labels"], d["names"]
        self.original_shapes = d["original_shapes"]
        self.tag = "n%d" % per_class
        diff = np.abs(self.images.astype(np.int16) - self.images[..., [1, 2, 0]]).max(axis=(1, 2, 3))
        self.gray = diff <= 2  # FER2013 / CK+ are grayscale, AffectNet / RAF-DB colour

    def __len__(self):
        return len(self.labels)


# ----------------------------------------------------------------------------------------------------------------
# 2. Model (with a cache on disk: image_processing/cache/fer2025/<name>_<tag>.npy)
# ----------------------------------------------------------------------------------------------------------------
_model: Optional[EmotionRecognizer] = None


def model() -> EmotionRecognizer:
    global _model
    if _model is None:
        _model = EmotionRecognizer(providers=["CPUExecutionProvider"])  # CoreML was 2x slower on this model
    return _model


def run(sample: Sample, name: str, transform: Transform = identity, batch: int = 64,
        subset: Optional[np.ndarray] = None, fill: Optional[np.ndarray] = None) -> np.ndarray:
    """Probabilities (n, 7) when `transform` is applied to every image. A name is never run twice (cache), so
    the name must contain every parameter value of the transform.

    subset (bool mask) + fill: run the model only on the subset; the other rows are copied from `fill`."""
    cache_file = os.path.join(CACHE_DIR, "%s_%s.npy" % (name, sample.tag))
    if os.path.exists(cache_file):
        return np.load(cache_file)
    start = time.time()
    rows = np.arange(len(sample)) if subset is None else np.where(subset)[0]
    probs = np.zeros((len(sample), len(EMOTIONS)), np.float32) if fill is None else fill.astype(np.float32).copy()
    with ThreadPoolExecutor(8) as pool:
        for s in range(0, len(rows), batch):
            idx = rows[s:s + batch]
            images = list(pool.map(lambda i: transform(sample.images[i], i), idx))
            probs[idx] = model().predict(images)[0]
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(cache_file, probs)
    print("  %-40s %.1f%%  (%.0f s)" % (name, 100 * accuracy(sample, probs), time.time() - start), flush=True)
    return probs


# ----------------------------------------------------------------------------------------------------------------
# 3. Metrics
# ----------------------------------------------------------------------------------------------------------------
def accuracy(sample: Sample, probs: np.ndarray) -> float:
    return float((probs.argmax(1) == sample.labels).mean())


def accuracy_on(sample: Sample, probs: np.ndarray, subset: np.ndarray) -> float:
    return float((probs[subset].argmax(1) == sample.labels[subset]).mean())


def recall_per_class(sample: Sample, probs: np.ndarray) -> np.ndarray:
    pred = probs.argmax(1)
    return np.array([(pred[sample.labels == k] == k).mean() for k in range(len(EMOTIONS))])


def paired_bootstrap(sample: Sample, probs_ref: np.ndarray, probs_new: np.ndarray, n_boot: int = 1000,
                     seed: int = 0):
    """Accuracy difference (new - ref) and its 95% CI from resampling the same images for both conditions."""
    diff = ((probs_new.argmax(1) == sample.labels).astype(np.float32)
            - (probs_ref.argmax(1) == sample.labels).astype(np.float32))
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def score(sample: Sample, probs: np.ndarray, ref: Optional[np.ndarray] = None) -> Dict:
    """Accuracy, and the paired difference to `ref` if given (json-ready)."""
    out = {"accuracy": accuracy(sample, probs)}
    if ref is not None:
        d, lo, hi = paired_bootstrap(sample, ref, probs)
        out.update(delta=d, ci95=[lo, hi], significant=bool(lo > 0 or hi < 0))
    return out


def acc_cell(s: Dict, bold: bool = False) -> str:
    """'56.3%' and ' *' when significantly different from the reference."""
    text = "%.1f%%" % (100 * s["accuracy"])
    if s.get("significant"):
        text += " *"
    return "**%s**" % text if bold else text


def affected_cell(n: int, total: int) -> str:
    share = 100.0 * n / total
    return "%s (%s%%)" % ("{:,}".format(n), ("%.1f" % share) if 0 < share < 10 else "%.0f" % share)


def mix(flagged: np.ndarray, probs_fixed: np.ndarray, probs_orig: np.ndarray) -> np.ndarray:
    """Probabilities when only the flagged images are processed (the others keep their original prediction)."""
    return np.where(flagged[:, None], probs_fixed, probs_orig)


# ----------------------------------------------------------------------------------------------------------------
# 4. Report
# ----------------------------------------------------------------------------------------------------------------
def write_report(step: str, title: str, intro: List[str], sections, data: Dict):
    """Write results/<step>.md and results/<step>.json."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    md = ["# " + title, ""] + intro + [""]
    for heading, lines in sections:
        md += ["## " + heading, ""] + lines + [""]
    md += ["`*` = significantly different from the reference (no processing) on the same images: 95% CI of a "
           "paired bootstrap over images (1000 rounds) excludes 0. **Bold** = best row of the table."]
    md_path = os.path.join(RESULTS_DIR, step + ".md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(RESULTS_DIR, step + ".json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print("\n".join(md))
    print("\nWrote", md_path)


def save_examples(path: str, rows, tile: int = 150):
    common.save_example_grid(path, rows, tile)
