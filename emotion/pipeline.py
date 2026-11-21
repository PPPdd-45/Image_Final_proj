"""Per-frame emotion pipeline for a webcam / video stream, built on THA4's MediaPipe front end.

    frame (RGB) -> MediaPipe FaceLandmarker (VIDEO mode, 1 face)
                     |- 478 landmarks -> square face crop (crop_scale x landmark box) -> EmotionRecognizer
                     |                     -> 7 emotion probabilities + valence + arousal -> EMA + hysteresis -> label
                     '- 52 blendshapes + head transform -> THA4 converter -> 45 THA4 pose parameters

MediaPipe runs once per frame and feeds both branches, so emotion recognition adds only the emotion model's cost.

Smoothing (evaluated on RAVDESS at 15 fps, see results/ravdess/report.md): an exponential moving average of the
probabilities with time constant `ema_tau` seconds (0.19 s == weight 0.3 per frame at 15 fps, as evaluated), which
halved the label switches per second. On top of that, `hold` seconds of hysteresis: the displayed label changes
only after another class has led the smoothed probabilities for that long (not evaluated on RAVDESS).
"""
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy

from emotion.face_crop import crop_face, landmark_box
from emotion.recognizer import EMOTIONS, EmotionRecognizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACE_LANDMARKER = os.path.join(REPO, "models", "face_landmarker_v2_with_blendshapes.task")


@dataclass
class FrameResult:
    detected: bool
    box: Optional[Tuple[float, float, float]] = None  # crop centre x, y and side, in pixels
    probs: Optional[numpy.ndarray] = None  # raw, EMOTIONS order
    smoothed: Optional[numpy.ndarray] = None  # after EMA
    label: Optional[str] = None  # after EMA + hysteresis
    valence: float = 0.0  # after EMA
    arousal: float = 0.0  # after EMA
    blendshapes: Dict[str, float] = field(default_factory=dict)
    tha_pose: Optional[List[float]] = None
    ms: Dict[str, float] = field(default_factory=dict)


class EmotionSmoother:
    def __init__(self, ema_tau=0.19, hold=0.3):
        self.ema_tau, self.hold = ema_tau, hold
        self.reset()

    def reset(self):
        self.state, self.va, self.t = None, numpy.zeros(2), None
        self.label, self.candidate, self.candidate_since = None, None, None

    def update(self, probs, valence, arousal, t):
        va = numpy.array([valence, arousal])
        if self.state is None:
            self.state, self.va = probs.copy(), va
        else:
            a = 1.0 - numpy.exp(-max(t - self.t, 1e-3) / self.ema_tau)
            self.state = a * probs + (1 - a) * self.state
            self.va = a * va + (1 - a) * self.va
        self.t = t
        lead = EMOTIONS[int(self.state.argmax())]
        if self.label is None or lead == self.label:
            self.label, self.candidate = lead, None
        elif lead != self.candidate:
            self.candidate, self.candidate_since = lead, t
        elif t - self.candidate_since >= self.hold:
            self.label, self.candidate = lead, None
        return self.state, self.label, float(self.va[0]), float(self.va[1])


class EmotionPipeline:
    def __init__(self, model_path=None, crop_scale=1.25, ema_tau=0.19, hold=0.3, tha_pose=True, providers=None):
        import mediapipe
        self.mp = mediapipe
        options = mediapipe.tasks.vision.FaceLandmarkerOptions(
            base_options=mediapipe.tasks.BaseOptions(model_asset_path=FACE_LANDMARKER),
            running_mode=mediapipe.tasks.vision.RunningMode.VIDEO,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1)
        self.landmarker = mediapipe.tasks.vision.FaceLandmarker.create_from_options(options)
        self.recognizer = EmotionRecognizer(model_path, providers) if model_path else EmotionRecognizer(
            providers=providers)
        self.crop_scale = crop_scale
        self.smoother = EmotionSmoother(ema_tau, hold)
        self.converter = None
        if tha_pose:
            from tha_mediapipe import MediaPoseFacePoseConverter00
            self.converter = MediaPoseFacePoseConverter00()
        self.last_ts = -1

    def process(self, frame_rgb, timestamp_s=None) -> FrameResult:
        """frame_rgb: HxWx3 uint8 RGB. timestamp_s: frame time in seconds (default: wall clock)."""
        t = time.perf_counter() if timestamp_s is None else timestamp_s
        ts = max(int(round(t * 1000)), self.last_ts + 1)  # MediaPipe VIDEO mode needs increasing timestamps
        self.last_ts = ts
        t0 = time.perf_counter()
        res = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=numpy.ascontiguousarray(frame_rgb)), ts)
        t1 = time.perf_counter()
        if not res.face_landmarks:
            return FrameResult(False, ms={"mediapipe": (t1 - t0) * 1000})
        lm = numpy.array([[p.x, p.y] for p in res.face_landmarks[0]])
        h, w = frame_rgb.shape[:2]
        cx, cy, side = landmark_box(lm, w, h)
        crop = crop_face(frame_rgb, lm, self.recognizer.size, self.crop_scale)
        probs, valence, arousal = self.recognizer.predict_one(crop)
        t2 = time.perf_counter()
        smoothed, label, v, a = self.smoother.update(probs, valence, arousal, t)
        blendshapes = {c.category_name: c.score for c in res.face_blendshapes[0]}
        pose = None
        if self.converter is not None:
            from tha_mediapipe import MediaPipeFacePose
            pose = self.converter.convert(
                MediaPipeFacePose(blendshapes, numpy.array(res.facial_transformation_matrixes[0])))
        t3 = time.perf_counter()
        return FrameResult(True, (cx, cy, side * self.crop_scale), probs, smoothed, label, v, a, blendshapes, pose,
                           {"mediapipe": (t1 - t0) * 1000, "emotion": (t2 - t1) * 1000, "tha_pose": (t3 - t2) * 1000})

    def close(self):
        self.landmarker.close()
