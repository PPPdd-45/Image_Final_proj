"""Square face crop from MediaPipe FaceLandmarker landmarks.

Shared by the offline evaluation (evaluation/extract_ravdess.py) and the webcam pipeline (emotion/pipeline.py), so that the emotion models
see the same kind of crop in both. The crop is centred on the landmark bounding box and its side is
`scale` x the larger side of that box. No rotation alignment (AffectNet-trained models are trained on unaligned
face boxes). Pixels outside the frame are filled by replicating the border.
"""
import cv2
import numpy


def landmark_box(landmarks_xy, width, height):
    """(cx, cy, side) in pixels of the landmark bounding box; landmarks_xy are MediaPipe's normalized (x, y)."""
    pts = numpy.asarray(landmarks_xy, numpy.float64)[:, :2] * (width, height)
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)


def crop_face(rgb, landmarks_xy, size, scale=1.25):
    h, w = rgb.shape[:2]
    cx, cy, side = landmark_box(landmarks_xy, w, h)
    s = size / (side * scale)
    m = numpy.float32([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]])
    return cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def recrop(crop, stored_scale, scale):
    """A crop at `scale` from a stored centred crop made at a larger `stored_scale` (same centre)."""
    n = crop.shape[0]
    side = int(round(n * scale / stored_scale))
    o = (n - side) // 2
    return crop[o:o + side, o:o + side]
