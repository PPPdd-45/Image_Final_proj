"""Classical face-clarifying preprocessing for FER2025 (OpenCV, CPU).

Every pipeline maps a decoded image (any mode, ~75x75) to a uint8 RGB array of
CANVAS x CANVAS. The model-side resize to 224 and normalisation happen later.

Stages (applied in this order when enabled):
  align    YuNet finds 5 landmarks (eyes, nose, mouth corners); a similarity
           transform puts eyes level at fixed positions with a fixed eye
           distance, so brows/eyes/mouth land at the same pixels in every image.
           If no face is found, falls back to a plain resize (logged as align_ok=False).
  gray     Rec.601 luminance replicated to 3 channels. FER2025 mixes grayscale and
           RGB sources; colour carries little expression information but does tell
           the model which source dataset an image came from.
  denoise  Edge-preserving bilateral filter: removes JPEG blocking / sensor noise
           (amplified by upscaling 75 px images) while keeping feature edges.
  clahe    Contrast-Limited Adaptive Histogram Equalisation on luminance: evens out
           lighting and shadows locally, raising the contrast of brows, eye folds,
           nasolabial lines and the mouth.
  sharpen  Unsharp mask: restores edge acuity lost to low resolution / upscaling.
"""
import os

import cv2
import numpy as np

CANVAS = 112
_HERE = os.path.dirname(os.path.abspath(__file__))
YUNET_PATH = os.path.join(_HERE, "..", "..", "models", "face_detection_yunet_2023mar.onnx")

# ArcFace 112x112 5-point template (right eye, left eye, nose, mouth R, mouth L in image
# coords), rescaled to match FER2025's own framing of face crops: eyes at ~37% of the
# height, eye distance ~36% of the width, brows and mouth inside the crop.
_ARC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                 [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
TEMPLATE = (_ARC - 56.0) * 1.15 + np.array([56.0, 47.0], np.float32)
TEMPLATE *= CANVAS / 112.0

PIPELINES = {
    "base":         [],
    "gray":         ["gray"],
    "gray_clahe":   ["gray", "clahe"],
    "gray_sharp":   ["gray", "denoise", "sharpen"],
    "gray_align":   ["align", "gray"],
    "full":         ["align", "gray", "denoise", "clahe", "sharpen"],
}


class Preprocessor:
    def __init__(self, stages, clahe_clip=2.0, clahe_tiles=4, bilateral=(5, 25, 5),
                 unsharp_sigma=1.2, unsharp_amount=0.8, detect_upscale=3, score_thr=0.6, min_eye_dist=8.0):
        self.stages = list(stages)
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tiles, clahe_tiles))
        self.bilateral = bilateral
        self.unsharp_sigma, self.unsharp_amount = unsharp_sigma, unsharp_amount
        self.detect_upscale, self.score_thr = detect_upscale, score_thr
        self.min_eye_dist = min_eye_dist  # source px; smaller faces (whole scenes) are not aligned
        self._det = None

    # -- geometry ---------------------------------------------------------
    def _detector(self, w, h):
        if self._det is None:
            self._det = cv2.FaceDetectorYN.create(YUNET_PATH, "", (w, h), self.score_thr, 0.3, 50)
        self._det.setInputSize((w, h))
        return self._det

    def landmarks(self, rgb):
        """5x2 landmarks in rgb's pixel coords, or None. Detection runs on an upscaled
        copy because YuNet is unreliable on faces this small. Also sets self.last_eye_dist
        (eye distance in source pixels; small = whole-scene image with a small face)."""
        self.last_eye_dist = 0.0
        s = self.detect_upscale
        big = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        bgr = cv2.cvtColor(big, cv2.COLOR_RGB2BGR)
        _, faces = self._detector(big.shape[1], big.shape[0]).detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3])  # largest face
        pts = f[4:14].reshape(5, 2).astype(np.float32) / s
        self.last_eye_dist = float(np.linalg.norm(pts[0] - pts[1]))
        return pts

    def align(self, rgb, pts=None):
        """pts: precomputed landmarks (from landmarks()), or None to detect now.
        Pass pts=False to mean 'already detected, no usable face'."""
        if pts is None:
            pts = self.landmarks(rgb)
            if pts is not None and self.last_eye_dist < self.min_eye_dist:
                pts = None
        M = None
        if pts is not None and pts is not False:
            M, _ = cv2.estimateAffinePartial2D(np.asarray(pts, np.float32), TEMPLATE, method=cv2.LMEDS)
        if M is None:
            return cv2.resize(rgb, (CANVAS, CANVAS), interpolation=cv2.INTER_LANCZOS4), False
        out = cv2.warpAffine(rgb, M, (CANVAS, CANVAS), flags=cv2.INTER_LANCZOS4,
                             borderMode=cv2.BORDER_REFLECT_101)
        return out, True

    # -- photometry -------------------------------------------------------
    @staticmethod
    def _luma(rgb):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    def _on_luma(self, rgb, fn):
        """Apply fn to luminance only (keeps hue for colour pipelines)."""
        if rgb[..., 0].tobytes() == rgb[..., 1].tobytes() == rgb[..., 2].tobytes():
            y = fn(rgb[..., 0])
            return np.repeat(y[..., None], 3, axis=2)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[..., 0] = fn(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    def _unsharp(self, y):
        blur = cv2.GaussianBlur(y, (0, 0), self.unsharp_sigma)
        return cv2.addWeighted(y, 1 + self.unsharp_amount, blur, -self.unsharp_amount, 0)

    # -- main ---------------------------------------------------------------
    def __call__(self, rgb, pts=None):
        """rgb: HxWx3 uint8; pts: optional cached landmarks (see align()).
        Returns (CANVASxCANVASx3 uint8, align_ok or None)."""
        align_ok = None
        if "align" in self.stages:
            x, align_ok = self.align(rgb, pts)
        else:
            x = cv2.resize(rgb, (CANVAS, CANVAS), interpolation=cv2.INTER_LANCZOS4)
        if "gray" in self.stages:
            x = np.repeat(self._luma(x)[..., None], 3, axis=2)
        if "denoise" in self.stages:
            d, sc, ss = self.bilateral
            x = cv2.bilateralFilter(x, d, sc, ss)
        if "clahe" in self.stages:
            x = self._on_luma(x, self.clahe.apply)
        if "sharpen" in self.stages:
            x = self._on_luma(x, self._unsharp)
        return np.ascontiguousarray(x), align_ok


def make(name, **kw):
    return Preprocessor(PIPELINES[name], **kw)
