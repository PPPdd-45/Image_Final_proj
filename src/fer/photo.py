"""Photometric filters used as *augmentation* and *conditional* preprocessing.

Unlike fer.preprocess (fixed pipelines), these keep colour and operate on the cached
112x112 uint8 RGB `base` arrays, so they can be applied per batch during training.

  contrast(X)          per-image contrast score: robust luminance spread (p98 - p2) / 255
  clahe(img, clip)     CLAHE on luminance only (LAB L channel), hue preserved
  sharpen(img, amt)    bilateral denoise + unsharp mask on luminance only
  FilterAug            random CLAHE / denoise+sharpen / grayscale, each with its own probability
  condition(X, s, thr) deterministic CLAHE for images whose contrast score s < thr
"""
import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def luma(X):
    """X: (..., H, W, 3) uint8 -> float32 luminance (..., H, W)."""
    return X.astype(np.float32) @ LUMA


def contrast(X, chunk=2048, lo=2, hi=98):
    """Robust contrast score per image in [0, 1]: (p_hi - p_lo) of luminance / 255.
    Insensitive to a few specular or black-border pixels, unlike min/max."""
    out = []
    for s in range(0, len(X), chunk):
        y = luma(np.asarray(X[s:s + chunk])).reshape(min(chunk, len(X) - s), -1)
        p = np.percentile(y, [lo, hi], axis=1)
        out.append((p[1] - p[0]) / 255.0)
    return np.concatenate(out).astype(np.float32)


def _is_gray(img):
    return np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2])


def _on_luma(img, fn):
    if _is_gray(img):
        return np.repeat(fn(np.ascontiguousarray(img[..., 0]))[..., None], 3, axis=2)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = fn(np.ascontiguousarray(lab[..., 0]))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


_CLAHE = {}


def clahe(img, clip=2.0, tiles=4):
    key = (round(float(clip), 2), tiles)
    if key not in _CLAHE:
        _CLAHE[key] = cv2.createCLAHE(clipLimit=key[0], tileGridSize=(tiles, tiles))
    return _on_luma(img, _CLAHE[key].apply)


def sharpen(img, amount=0.8, sigma=1.2):
    def fn(y):
        y = cv2.bilateralFilter(y, 5, 25, 5)
        b = cv2.GaussianBlur(y, (0, 0), sigma)
        return cv2.addWeighted(y, 1 + amount, b, -amount, 0)
    return _on_luma(img, fn)


def gray(img):
    return np.repeat(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)


def condition(X, score, thr, clip=2.0):
    """Copy of X with CLAHE applied to every image whose contrast score < thr."""
    X = np.array(X, copy=True)
    for i in np.flatnonzero(score < thr):
        X[i] = clahe(X[i], clip)
    return X


class FilterAug:
    """Random classical filters on a uint8 NHWC batch (CPU, before the GPU batcher).
    Each image independently gets at most one of CLAHE / denoise+sharpen, then
    independently grayscale. Strengths are random so the model never sees one fixed look."""

    def __init__(self, p_clahe=0.25, p_sharp=0.2, p_gray=0.2, clip=(1.0, 3.0), amount=(0.4, 1.2), seed=0):
        self.p_clahe, self.p_sharp, self.p_gray = p_clahe, p_sharp, p_gray
        self.clip, self.amount = clip, amount
        self.rng = np.random.default_rng(seed)

    def __call__(self, X, skip_clahe=None):
        X = np.array(X, copy=True)
        u = self.rng.random((len(X), 2))
        for i in range(len(X)):
            if u[i, 0] < self.p_clahe and not (skip_clahe is not None and skip_clahe[i]):
                X[i] = clahe(X[i], self.rng.uniform(*self.clip))
            elif self.p_clahe <= u[i, 0] < self.p_clahe + self.p_sharp:
                X[i] = sharpen(X[i], self.rng.uniform(*self.amount))
            if u[i, 1] < self.p_gray:
                X[i] = gray(X[i])
        return X
