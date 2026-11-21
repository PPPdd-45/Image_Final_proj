"""Run THA4's face-reading front end (MediaPipe FaceLandmarker -> blendshapes -> THA4 pose converter)
on a folder of labelled still images, and save the features for offline emotion experiments.

This is exactly what character_model_mediapipe_puppeteer(_ort).py does per webcam frame, but in
IMAGE mode on files. No webcam, no GUI, no torch.

Labels are taken from the nearest parent folder whose name is an emotion (e.g. .../Happy/001.png).
The "subset" of an image is the path from the root down to that folder (e.g. "FineFace/train").

    python evaluation\\extract_syntfer.py <image_root> <out.npz> [--limit-per-class N]
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: emotion/, tha_mediapipe/
import argparse
import multiprocessing
import os
import random
import sys
import time
from collections import defaultdict

import numpy

EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
EMOTION_ALIASES = {
    "anger": "anger", "angry": "anger",
    "disgust": "disgust", "disgusted": "disgust",
    "fear": "fear", "fearful": "fear", "afraid": "fear",
    "happiness": "happiness", "happy": "happiness", "joy": "happiness",
    "neutral": "neutral", "neutrality": "neutral",
    "sadness": "sadness", "sad": "sadness",
    "surprise": "surprise", "surprised": "surprise",
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MODEL_PATH = "models/face_landmarker_v2_with_blendshapes.task"


def find_images(root):
    items = []
    for dirpath, _, filenames in os.walk(root):
        rel_parts = os.path.relpath(dirpath, root).split(os.sep)
        label, label_depth = None, None
        for depth in range(len(rel_parts) - 1, -1, -1):
            key = rel_parts[depth].lower().strip()
            if key in EMOTION_ALIASES:
                label, label_depth = EMOTION_ALIASES[key], depth
                break
        if label is None:
            continue
        subset = "/".join(p for p in rel_parts[:label_depth] if p != ".") or "."
        for f in filenames:
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                items.append((os.path.join(dirpath, f), subset, label))
    return items


# ----------------------------- worker -----------------------------
_landmarker = None
_converter = None
_pad = 0.0


def _init_worker(pad):
    global _landmarker, _converter, _pad
    import mediapipe
    from tha_mediapipe.face_pose_converter import MediaPoseFacePoseConverter00
    options = mediapipe.tasks.vision.FaceLandmarkerOptions(
        base_options=mediapipe.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mediapipe.tasks.vision.RunningMode.IMAGE,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1)
    _landmarker = mediapipe.tasks.vision.FaceLandmarker.create_from_options(options)
    _converter = MediaPoseFacePoseConverter00()
    _pad = pad


def _process(path):
    import cv2
    import mediapipe
    from scipy.spatial.transform import Rotation
    from tha_mediapipe.mediapipe_face_pose import MediaPipeFacePose

    data = numpy.fromfile(path, dtype=numpy.uint8)  # works with non-ASCII paths, unlike cv2.imread
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if _pad > 0:  # dataset images are tight face crops; FaceLandmarker detects better with some margin
        h, w = rgb.shape[:2]
        p = int(round(_pad * max(h, w)))
        rgb = cv2.copyMakeBorder(rgb, p, p, p, p, cv2.BORDER_REPLICATE)
    t0 = time.perf_counter()
    result = _landmarker.detect(mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB,
                                                data=numpy.ascontiguousarray(rgb)))
    if len(result.face_blendshapes) == 0:
        return {"detected": False, "ms": (time.perf_counter() - t0) * 1000}
    blendshapes = {c.category_name: c.score for c in result.face_blendshapes[0]}
    matrix = numpy.array(result.facial_transformation_matrixes[0])
    euler = Rotation.from_matrix(matrix[0:3, 0:3]).as_euler("xyz", degrees=True)
    tha_pose = _converter.convert(MediaPipeFacePose(blendshapes, matrix))
    return {"detected": True, "blendshapes": blendshapes, "euler": euler, "tha_pose": tha_pose,
            "ms": (time.perf_counter() - t0) * 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root")
    parser.add_argument("out")
    parser.add_argument("--limit-per-class", type=int, default=0,
                        help="max images per (subset, emotion); 0 = all")
    parser.add_argument("--pad", type=float, default=0.25, help="border added on each side, fraction of size")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = find_images(args.root)
    if not items:
        sys.exit("No labelled images found under %s (expected emotion-named folders)." % args.root)
    if args.limit_per_class > 0:
        groups = defaultdict(list)
        for it in items:
            groups[(it[1], it[2])].append(it)
        rng = random.Random(args.seed)
        items = []
        for key in sorted(groups):
            g = groups[key]
            rng.shuffle(g)
            items.extend(g[:args.limit_per_class])

    counts = defaultdict(int)
    for _, subset, label in items:
        counts[(subset, label)] += 1
    print("Images to process: %d" % len(items))
    for (subset, label), n in sorted(counts.items()):
        print("  %-40s %-10s %6d" % (subset, label, n))

    from tha_mediapipe.mediapipe_constants import BLENDSHAPE_NAMES
    from tha_mediapipe.pose_parameters import get_pose_parameters
    pose_params = get_pose_parameters()
    tha_names = [pose_params.get_parameter_name(i) for i in range(pose_params.get_parameter_count())]

    n = len(items)
    detected = numpy.zeros(n, bool)
    blend = numpy.full((n, len(BLENDSHAPE_NAMES)), numpy.nan, numpy.float32)
    euler = numpy.full((n, 3), numpy.nan, numpy.float32)
    tha = numpy.full((n, len(tha_names)), numpy.nan, numpy.float32)
    ms = numpy.full(n, numpy.nan, numpy.float32)
    readable = numpy.ones(n, bool)

    t_start = time.time()
    with multiprocessing.Pool(args.workers, initializer=_init_worker, initargs=(args.pad,)) as pool:
        for i, r in enumerate(pool.imap(_process, [it[0] for it in items], chunksize=16)):
            if r is None:
                readable[i] = False
            else:
                ms[i] = r["ms"]
                if r["detected"]:
                    detected[i] = True
                    blend[i] = [r["blendshapes"].get(k, 0.0) for k in BLENDSHAPE_NAMES]
                    euler[i] = r["euler"]
                    tha[i] = r["tha_pose"]
            if (i + 1) % 2000 == 0 or i + 1 == n:
                el = time.time() - t_start
                print("  %d/%d  (%.0f img/s, ETA %.0f min)" % (i + 1, n, (i + 1) / el, (n - i - 1) / ((i + 1) / el) / 60),
                      flush=True)

    numpy.savez_compressed(
        args.out,
        paths=numpy.array([os.path.relpath(it[0], args.root) for it in items]),
        subsets=numpy.array([it[1] for it in items]),
        labels=numpy.array([EMOTIONS.index(it[2]) for it in items]),
        emotions=numpy.array(EMOTIONS),
        detected=detected, readable=readable,
        blendshapes=blend, blendshape_names=numpy.array(BLENDSHAPE_NAMES),
        euler=euler, tha_pose=tha, tha_pose_names=numpy.array(tha_names),
        mediapipe_ms=ms)
    print("Detection rate: %.1f%% (%d/%d), unreadable: %d" % (100 * detected.mean(), detected.sum(), n, (~readable).sum()))
    print("MediaPipe time: %.1f ms/image (median, per worker)" % numpy.nanmedian(ms))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
