"""Run the webcam front end on RAVDESS speech videos, frame by frame, and save per-frame features + face crops.

RAVDESS (Livingstone & Russo 2018, PLoS ONE 13(5): e0196391; CC BY-NC-SA 4.0): 24 actors, frontal 1280x720 30 fps
video. File name: modality-vocal-emotion-intensity-statement-repetition-actor.mp4, emotion 01 neutral 02 calm
03 happy 04 sad 05 angry 06 fearful 07 disgust 08 surprised; intensity 01 normal 02 strong (neutral: normal only).

Per clip, like the webcam app: MediaPipe FaceLandmarker in VIDEO mode (tracking across frames) on every
`--stride`-th frame (default 2 -> 15 fps), blendshapes -> THA4 pose converter, and a square face crop from the
landmarks (emotion/face_crop.py), stored at a wide scale so that tighter crops can be cut from it later.

    python evaluation\\extract_ravdess.py datasets\\RAVDESS results\\ravdess
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: emotion/, tha_mediapipe/
import argparse
import glob
import multiprocessing
import os
import time

import numpy

MODEL_PATH = "models/face_landmarker_v2_with_blendshapes.task"
RAVDESS_EMOTIONS = {1: "neutral", 2: "calm", 3: "happiness", 4: "sadness", 5: "anger", 6: "fear", 7: "disgust",
                    8: "surprise"}
CROP_SIZE = 320
CROP_SCALE = 1.6  # stored crop; evaluation cuts the model's crop (e.g. scale 1.25) out of its centre


def parse_name(path):
    m, v, e, i, s, r, a = (int(x) for x in os.path.splitext(os.path.basename(path))[0].split("-"))
    return {"modality": m, "vocal": v, "emotion": RAVDESS_EMOTIONS[e], "intensity": i, "statement": s,
            "repetition": r, "actor": a}


def process_clip(job):
    import cv2
    import mediapipe
    from scipy.spatial.transform import Rotation
    from emotion.face_crop import crop_face
    from tha_mediapipe.mediapipe_constants import BLENDSHAPE_NAMES
    from tha_mediapipe.mediapipe_face_pose import MediaPipeFacePose
    from tha_mediapipe.face_pose_converter import MediaPoseFacePoseConverter00

    path, crop_dir, stride = job
    os.makedirs(crop_dir, exist_ok=True)
    options = mediapipe.tasks.vision.FaceLandmarkerOptions(
        base_options=mediapipe.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mediapipe.tasks.vision.RunningMode.VIDEO,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1)
    converter = MediaPoseFacePoseConverter00()
    rows = []
    with mediapipe.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t0 = time.perf_counter()
                res = landmarker.detect_for_video(
                    mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=rgb), int(round(i * 1000 / fps)))
                ms = (time.perf_counter() - t0) * 1000
                row = {"frame": i, "t": i / fps, "ms": ms, "detected": bool(res.face_landmarks)}
                if res.face_landmarks:
                    lm = numpy.array([[p.x, p.y] for p in res.face_landmarks[0]])
                    crop = crop_face(rgb, lm, CROP_SIZE, CROP_SCALE)
                    name = "%03d.jpg" % i
                    cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                                 [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(os.path.join(crop_dir, name))
                    bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
                    matrix = numpy.array(res.facial_transformation_matrixes[0])
                    row.update(crop=name, blendshapes=[bs.get(k, 0.0) for k in BLENDSHAPE_NAMES],
                               euler=Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz", degrees=True),
                               tha_pose=converter.convert(MediaPipeFacePose(bs, matrix)))
                rows.append(row)
            i += 1
        cap.release()
    return path, fps, i, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root")
    parser.add_argument("out")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    from tha_mediapipe.mediapipe_constants import BLENDSHAPE_NAMES
    from tha_mediapipe.pose_parameters import get_pose_parameters
    pp = get_pose_parameters()
    tha_names = [pp.get_parameter_name(i) for i in range(pp.get_parameter_count())]

    clips = sorted(glob.glob(os.path.join(args.root, "Actor_*", "02-01-*.mp4")))  # video-only, speech
    print("clips:", len(clips))
    crops_root = os.path.join(args.out, "crops")
    jobs = [(c, os.path.join(crops_root, os.path.splitext(os.path.relpath(c, args.root))[0]), args.stride)
            for c in clips]

    meta = {k: [] for k in ["file", "emotion", "intensity", "statement", "repetition", "actor", "fps", "n_video_frames"]}
    fr = {k: [] for k in ["clip", "frame", "t", "ms", "detected", "crop", "blendshapes", "euler", "tha_pose"]}
    nb, nt = len(BLENDSHAPE_NAMES), len(tha_names)
    t_start = time.time()
    with multiprocessing.Pool(args.workers) as pool:
        for ci, (path, fps, n, rows) in enumerate(pool.imap(process_clip, jobs)):
            info = parse_name(path)
            meta["file"].append(os.path.relpath(path, args.root))
            for k in ["emotion", "intensity", "statement", "repetition", "actor"]:
                meta[k].append(info[k])
            meta["fps"].append(fps)
            meta["n_video_frames"].append(n)
            for r in rows:
                fr["clip"].append(ci)
                for k in ["frame", "t", "ms", "detected"]:
                    fr[k].append(r[k])
                det = r["detected"]
                fr["crop"].append(os.path.join(os.path.splitext(meta["file"][-1])[0], r["crop"]) if det else "")
                fr["blendshapes"].append(r["blendshapes"] if det else [numpy.nan] * nb)
                fr["euler"].append(r["euler"] if det else [numpy.nan] * 3)
                fr["tha_pose"].append(r["tha_pose"] if det else [numpy.nan] * nt)
            if (ci + 1) % 50 == 0 or ci + 1 == len(jobs):
                el = time.time() - t_start
                print("  %d/%d clips, %d frames (%.1f clips/s, ETA %.0f min)" % (
                    ci + 1, len(jobs), len(fr["clip"]), (ci + 1) / el, (len(jobs) - ci - 1) / ((ci + 1) / el) / 60),
                    flush=True)

    out = os.path.join(args.out, "ravdess_frames.npz")
    numpy.savez_compressed(
        out,
        clip_file=numpy.array(meta["file"]), clip_emotion=numpy.array(meta["emotion"]),
        clip_intensity=numpy.array(meta["intensity"]), clip_statement=numpy.array(meta["statement"]),
        clip_repetition=numpy.array(meta["repetition"]), clip_actor=numpy.array(meta["actor"]),
        clip_fps=numpy.array(meta["fps"]), clip_n_video_frames=numpy.array(meta["n_video_frames"]),
        clip=numpy.array(fr["clip"]), frame=numpy.array(fr["frame"]), t=numpy.array(fr["t"], numpy.float32),
        mediapipe_ms=numpy.array(fr["ms"], numpy.float32), detected=numpy.array(fr["detected"]),
        crop=numpy.array(fr["crop"]),
        blendshapes=numpy.array(fr["blendshapes"], numpy.float32), blendshape_names=numpy.array(BLENDSHAPE_NAMES),
        euler=numpy.array(fr["euler"], numpy.float32),
        tha_pose=numpy.array(fr["tha_pose"], numpy.float32), tha_pose_names=numpy.array(tha_names),
        crop_size=CROP_SIZE, crop_scale=CROP_SCALE)
    det = numpy.array(fr["detected"])
    print("frames %d, detection %.1f%%, MediaPipe %.1f ms/frame (median)" % (
        len(det), 100 * det.mean(), numpy.median(fr["ms"])))
    print("Saved", out)


if __name__ == "__main__":
    main()
