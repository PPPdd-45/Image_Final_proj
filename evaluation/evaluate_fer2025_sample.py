"""Zero-shot check of an emotion ONNX model on a SAMPLE of FER2025 (huggingface.co/datasets/linkyle910125/FER2025).

FER2025 is a re-upload of a merge of FER2013, AffectNet, CK+, RAF-DB (its data.json), balanced to ~230k images per
class by augmentation, all stored as 75x75 images. Caveats, which is why this is only a sample check:
  * AffectNet is part of it, and every HSEmotion / POSTER V2 / DDAMFN++ model was trained on AffectNet -> leakage.
  * Many images are augmented copies (rotations, crops) or near-identical video frames, so they are not independent.
  * The source of each image is not recorded; grayscale vs colour is used as a proxy (FER2013 / CK+ are grayscale,
    AffectNet / RAF-DB colour).
The sample: --chunks byte ranges of --chunk-mb MB spread evenly over each class tar (HTTP Range, no full download).
The whole 75x75 image is the model input (the images are already face crops), resized to the model size.

    python evaluation\\evaluate_fer2025_sample.py [--model enet_b0_8_va_mtl]
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: emotion/, tha_mediapipe/
import onnxruntime  # noqa: F401  (import before anything that may load other MSVC runtimes)

import argparse
import json
import os
import urllib.request

import cv2
import numpy
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from evaluate_hsemotion import MODELS, make_session, norm_of

EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
TARS = {"Angry": "anger", "Disgust": "disgust", "Fear": "fear", "Happy": "happiness", "Neutral": "neutral",
        "Sad": "sadness", "Surprise": "surprise"}
BASE = "https://huggingface.co/datasets/linkyle910125/FER2025/resolve/main/"
API = "https://huggingface.co/api/datasets/linkyle910125/FER2025/tree/main"


def fetch(url, start, n):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, start + n - 1),
                                               "User-Agent": "python-urllib"})
    return urllib.request.urlopen(req, timeout=300).read()


def tar_members(buf):
    """(name, data) of the complete members in a tar byte range (headers found by the 'ustar' magic)."""
    i = 0
    while i + 512 <= len(buf):
        h = buf[i:i + 512]
        if h[257:262] == b"ustar":
            size = int(h[124:136].split(b"\0")[0].strip() or b"0", 8)
            data = buf[i + 512:i + 512 + size]
            if len(data) == size:
                yield h[:100].split(b"\0")[0].decode("utf-8", "replace"), data
            i += 512 + (size + 511) // 512 * 512
        else:
            i += 512


def is_gray(rgb):
    return bool(numpy.abs(rgb[..., 0].astype(int) - rgb[..., 1]).max() <= 2 and
                numpy.abs(rgb[..., 1].astype(int) - rgb[..., 2]).max() <= 2)


def report(title, y, p):
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=range(7), zero_division=0)
    lines = ["### " + title, "", "accuracy %.1f%%, macro-F1 %.1f%%, n = %d" % (
        100 * accuracy_score(y, p), 100 * f1_score(y, p, average="macro", labels=range(7), zero_division=0), len(y)),
        "", "| class | precision | recall | F1 | n |", "|---|---|---|---|---|"]
    lines += ["| %s | %.0f%% | %.0f%% | %.0f%% | %d |" % (e, 100 * pr[i], 100 * rc[i], 100 * f1[i], n[i])
              for i, e in enumerate(EMOTIONS)]
    return lines + [""]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="enet_b0_8_va_mtl")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--chunks", type=int, default=5)
    parser.add_argument("--chunk-mb", type=float, default=8)
    parser.add_argument("--out", default="results/fer2025_sample")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sizes = {f["path"]: f["size"] for f in json.load(urllib.request.urlopen(API, timeout=60))}
    cache = os.path.join(args.out, "sample.npz")
    if os.path.exists(cache):
        z = numpy.load(cache)
        images, labels, offsets = list(z["images"]), list(z["labels"]), list(z["offsets"])
    else:
        images, labels, offsets = [], [], []
        for tar, emo in TARS.items():
            url, total, n0 = BASE + tar + ".tar", sizes[tar + ".tar"], len(images)
            for k in range(args.chunks):
                start = int(total * k / args.chunks) // 512 * 512
                for name, data in tar_members(fetch(url, start, int(args.chunk_mb * 1024 * 1024))):
                    if name.rsplit(".", 1)[-1].lower() in ("jpg", "jpeg", "png"):
                        bgr = cv2.imdecode(numpy.frombuffer(data, numpy.uint8), cv2.IMREAD_COLOR)
                        if bgr is not None:
                            images.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (75, 75)))
                            labels.append(EMOTIONS.index(emo))
                            offsets.append(k)
            print("%-9s %d images" % (tar, len(images) - n0), flush=True)
        numpy.savez_compressed(cache, images=numpy.stack(images), labels=numpy.array(labels),
                               offsets=numpy.array(offsets))
    images, y = numpy.stack(images), numpy.array(labels)
    gray = numpy.array([is_gray(im) for im in images])

    size, classes = MODELS[args.model]
    mean, std = norm_of(args.model)
    sess = make_session(os.path.join(args.model_dir, args.model + ".onnx"))
    inp = sess.get_inputs()[0].name
    logits = []
    for s in range(0, len(images), 128):
        x = numpy.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR) for im in images[s:s + 128]])
        x = ((x.astype(numpy.float32) / 255.0 - mean) / std).transpose(0, 3, 1, 2)
        logits.append(sess.run(None, {inp: numpy.ascontiguousarray(x)})[0])
    logits = numpy.concatenate(logits)[:, [classes.index(e) for e in EMOTIONS]]
    p = logits.argmax(1)

    md = ["# %s on a FER2025 sample (zero-shot)" % args.model, "",
          "%d images: %d byte ranges of %.0f MB spread over each class tar. %.0f%% grayscale. "
          "See the script docstring for why this is not a clean benchmark (AffectNet leakage, augmented duplicates)."
          % (len(y), args.chunks, args.chunk_mb, 100 * gray.mean()), ""]
    md += report("all sampled images", y, p)
    md += report("grayscale images (FER2013 / CK+-like)", y[gray], p[gray])
    md += report("colour images (AffectNet / RAF-DB-like; possible training-data leakage)", y[~gray], p[~gray])
    cm = confusion_matrix(y, p, labels=range(7))
    md += ["### confusion (all, rows true, %)", "", "| true \\ pred | " + " | ".join(e[:4] for e in EMOTIONS) + " |",
           "|---" * 8 + "|"]
    md += ["| %s | %s |" % (e, " | ".join("%.0f" % (100 * v / max(cm[i].sum(), 1)) for v in cm[i]))
           for i, e in enumerate(EMOTIONS)]
    with open(os.path.join(args.out, "report_%s.md" % args.model), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
