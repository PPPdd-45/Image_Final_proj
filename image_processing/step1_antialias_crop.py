"""Step 1: anti-aliased face crop (resampling).

Problem
    The webcam app (emotion/pipeline.py) crops with emotion.face_crop.crop_face(frame, landmarks, 224, 1.25):
    one cv2.warpAffine with bilinear interpolation straight from the full frame to 224x224. When the face region is
    bigger than 224 px, bilinear shrinking samples only the 4 nearest pixels and skips the rest, with no low-pass
    filter first -> aliasing (jagged edges, moire on hair / skin texture). The numbers in results/ were measured on
    a different path (warp to 320 px, JPEG, re-crop, INTER_AREA to 224), so they are not exactly what the app does.

Method
    Cut the square at full resolution first (translation only), then shrink it with cv2.INTER_AREA, which averages
    every source pixel that falls in a target pixel (a box low-pass filter + sampling in one step).

Experiment
    The stored crops cannot be used here (they were already resampled once), so the RAVDESS videos are read again
    and MediaPipe is run again, like evaluation/extract_ravdess.py. Each detected frame is cropped 3 ways:
        live_bilinear    current webcam code (emotion.face_crop.crop_face)
        antialiased      the new crop (antialiased_crop below)
        eval_reference   the path the numbers in results/ravdess/ were measured on
    The downscale ratio (crop side in source pixels / 224) is recorded per frame: aliasing only matters when it
    is well above 1, and a webcam close to the face gives a bigger ratio than RAVDESS.

Run:     python image_processing/step1_antialias_crop.py                     (all 24 actors, ~10-20 min)
         python image_processing/step1_antialias_crop.py --actors 1 2 3 4     (quick test)
Output:  image_processing/results/step1_antialias_crop.md / .json / _examples.png

If antialiased >= live_bilinear, replace crop_face in emotion/face_crop.py with antialiased_crop.
"""
import argparse
import glob
import multiprocessing
import os

import cv2
import numpy as np

import common
from emotion.face_crop import crop_face, landmark_box, recrop
from evaluation.extract_ravdess import CROP_SCALE as STORED_SCALE, CROP_SIZE as STORED_SIZE, parse_name

MODEL_SIZE = 224


# ----------------------------------------------------------------------------------------------------------------
# Image operations: three ways to get the 224x224 model input from a video frame
# ----------------------------------------------------------------------------------------------------------------
def antialiased_crop(rgb: np.ndarray, landmarks_xy: np.ndarray, size: int = MODEL_SIZE,
                     scale: float = common.MODEL_CROP_SCALE) -> np.ndarray:
    """Same square as crop_face (centre of the landmark box, side = scale x box), but shrunk with area averaging."""
    h, w = rgb.shape[:2]
    cx, cy, side = landmark_box(landmarks_xy, w, h)
    full = max(int(round(side * scale)), 1)  # crop side in source pixels

    # 1) cut the square at full resolution: translation only, so no detail is lost; outside the frame the border
    #    is replicated, as in crop_face
    shift = np.float32([[1, 0, full / 2 - cx], [0, 1, full / 2 - cy]])
    square = cv2.warpAffine(rgb, shift, (full, full), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2) shrink with INTER_AREA (low-pass + sampling); a face smaller than 224 px is enlarged with bilinear
    interpolation = cv2.INTER_AREA if full > size else cv2.INTER_LINEAR
    return cv2.resize(square, (size, size), interpolation=interpolation)


def live_bilinear_crop(rgb: np.ndarray, landmarks_xy: np.ndarray) -> np.ndarray:
    """What emotion/pipeline.py does today."""
    return crop_face(rgb, landmarks_xy, MODEL_SIZE, common.MODEL_CROP_SCALE)


def eval_reference_crop(rgb: np.ndarray, landmarks_xy: np.ndarray) -> np.ndarray:
    """What results/ravdess/ was measured on: extract_ravdess.py stores a 320 px JPEG crop at 1.6x, then
    evaluate_ravdess.py re-crops it to 1.25x and resizes it to 224 with INTER_AREA."""
    stored = crop_face(rgb, landmarks_xy, STORED_SIZE, STORED_SCALE)
    jpeg = cv2.imencode(".jpg", cv2.cvtColor(stored, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    stored = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    view = recrop(stored, STORED_SCALE, common.MODEL_CROP_SCALE)
    return cv2.resize(view, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA)


CROPS = {
    "live_bilinear": live_bilinear_crop,
    "antialiased": antialiased_crop,
    "eval_reference": eval_reference_crop,
}


def downscale_ratio(rgb: np.ndarray, landmarks_xy: np.ndarray) -> float:
    """Crop side in source pixels / 224 (>1 means the face is shrunk)."""
    h, w = rgb.shape[:2]
    return landmark_box(landmarks_xy, w, h)[2] * common.MODEL_CROP_SCALE / MODEL_SIZE


# ----------------------------------------------------------------------------------------------------------------
# Reading the videos (one worker process per clip, MediaPipe in VIDEO mode as in the webcam app)
# ----------------------------------------------------------------------------------------------------------------
def process_clip(job):
    """Worker: (video path, stride) -> the 3 crops + downscale ratio of every frame with a detected face."""
    import mediapipe

    path, stride = job
    options = mediapipe.tasks.vision.FaceLandmarkerOptions(
        base_options=mediapipe.tasks.BaseOptions(model_asset_path=common.FACE_LANDMARKER),
        running_mode=mediapipe.tasks.vision.RunningMode.VIDEO, num_faces=1)
    crops = {name: [] for name in CROPS}
    ratios = []
    with mediapipe.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        video = cv2.VideoCapture(path)
        fps = video.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        while True:
            ok, bgr = video.read()
            if not ok:
                break
            if i % stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=rgb), int(round(i * 1000 / fps)))
                if result.face_landmarks:
                    landmarks = np.array([[p.x, p.y] for p in result.face_landmarks[0]])
                    for name, crop in CROPS.items():
                        crops[name].append(crop(rgb, landmarks))
                    ratios.append(downscale_ratio(rgb, landmarks))
            i += 1
        video.release()
    return path, crops, ratios


def list_clips(video_dir: str, actors):
    """Speech video-only clips (02-01-*), without the calm class."""
    clips = sorted(glob.glob(os.path.join(video_dir, "Actor_*", "02-01-*.mp4")))
    clips = [c for c in clips if parse_name(c)["emotion"] in common.EMOTIONS]
    if actors:
        clips = [c for c in clips if parse_name(c)["actor"] in actors]
    if not clips:
        raise SystemExit("No RAVDESS clips found in %s (see datasets/README.md)" % video_dir)
    return clips


def run_all_clips(clips, stride: int, workers: int, model, example_path: str):
    """Model probabilities of every crop variant + labels, accumulated clip by clip (crops are not kept)."""
    probs = {name: [] for name in CROPS}
    frame_clip, ratios = [], []
    clip_label, clip_actor, clip_intensity = [], [], []
    example, largest_ratio = None, 0.0
    with multiprocessing.Pool(workers) as pool:
        for clip_id, (path, crops, clip_ratios) in enumerate(
                pool.imap(process_clip, [(c, stride) for c in clips])):
            info = parse_name(path)
            clip_label.append(common.EMOTIONS.index(info["emotion"]))
            clip_actor.append(info["actor"])
            clip_intensity.append(info["intensity"])
            frame_clip += [clip_id] * len(clip_ratios)
            ratios += clip_ratios
            for name in CROPS:
                probs[name].append(common.predict_images(model, crops[name]))
            if clip_ratios and max(clip_ratios) > largest_ratio:  # keep the most shrunk face as the example
                largest_ratio, j = max(clip_ratios), int(np.argmax(clip_ratios))
                example = [[("%s (x%.1f)" % (name, largest_ratio), crops[name][j]) for name in CROPS]]
            if (clip_id + 1) % 50 == 0 or clip_id + 1 == len(clips):
                print("  %d/%d clips, %d frames" % (clip_id + 1, len(clips), len(frame_clip)), flush=True)

    if example:
        common.save_example_grid(example_path, example)
    table = common.FrameTable(clip=np.array(frame_clip), label=np.array(clip_label)[frame_clip],
                              clip_actor=np.array(clip_actor), clip_intensity=np.array(clip_intensity))
    return table, {name: np.concatenate(p) for name, p in probs.items()}, np.array(ratios)


# ----------------------------------------------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------------------------------------------
RATIO_BINS = [(0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, np.inf)]


def ratio_table(table, probs, ratios):
    """Frame macro-F1 by how much the face was shrunk (aliasing grows with the ratio)."""
    lines = ["| downscale ratio | frames | " + " | ".join(CROPS) + " |", "|---|---|" + "---|" * len(CROPS)]
    for lo, hi in RATIO_BINS:
        sel = (ratios >= lo) & (ratios < hi)
        if sel.sum() == 0:
            continue
        f1 = [common.pct(common.macro_f1(table.label[sel], probs[n][sel].argmax(1))) for n in CROPS]
        lines.append("| %.1f - %s | %d | %s |" % (lo, "%.1f" % hi if np.isfinite(hi) else "max", sel.sum(),
                                                  " | ".join(f1)))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", default=common.DEFAULT_VIDEO_DIR, help="RAVDESS folder with Actor_01 ...")
    parser.add_argument("--actors", type=int, nargs="*", help="only these actors (default: all 24)")
    parser.add_argument("--stride", type=int, default=2, help="use every n-th video frame (2 = 15 fps, as before)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    tag = "stride%d" % args.stride + ("_actors" + "-".join(map(str, args.actors)) if args.actors else "")
    cache_file = os.path.join(common.CACHE_DIR, "step1_%s.npz" % tag)
    example_path = os.path.join(common.RESULTS_DIR, "step1_antialias_crop_examples.png")

    if os.path.exists(cache_file):
        c = np.load(cache_file)
        table = common.FrameTable(c["clip"], c["label"], c["clip_actor"], c["clip_intensity"])
        probs, ratios = {name: c["probs_" + name] for name in CROPS}, c["ratio"]
    else:
        clips = list_clips(args.videos, args.actors)
        print("clips: %d, workers: %d" % (len(clips), args.workers))
        table, probs, ratios = run_all_clips(clips, args.stride, args.workers, common.load_model(), example_path)
        os.makedirs(common.CACHE_DIR, exist_ok=True)
        np.savez(cache_file, clip=table.clip, label=table.label, clip_actor=table.clip_actor,
                 clip_intensity=table.clip_intensity, ratio=ratios, **{"probs_" + n: p for n, p in probs.items()})

    rows, data = common.comparison_report(table, probs, [
        common.Comparison("eval_reference", note="what results/ravdess/ measured"),
        common.Comparison("live_bilinear", "eval_reference", "how far the webcam app is from the reported number"),
        common.Comparison("antialiased", "live_bilinear", "main result: does anti-aliasing help the app?"),
        common.Comparison("antialiased", "eval_reference", "does the new crop match the reported number?"),
    ])
    data["downscale_ratio"] = {"median": float(np.median(ratios)), "p90": float(np.percentile(ratios, 90)),
                               "max": float(ratios.max())}
    common.write_report(
        "step1_antialias_crop",
        "Step 1: anti-aliased face crop",
        ["%d clips, %d frames (%s). Downscale ratio (crop side / 224): median %.2f, 90th percentile %.2f, max %.2f."
         % (len(np.unique(table.clip)), len(table), tag, np.median(ratios), np.percentile(ratios, 90), ratios.max()),
         "Example crops of the most shrunk face: step1_antialias_crop_examples.png"],
        [("Result", rows),
         ("Frame F1 by downscale ratio", ratio_table(table, probs, ratios)),
         ("Clip recall per class", common.recall_table(table, probs, list(CROPS)))],
        data)


if __name__ == "__main__":
    main()
