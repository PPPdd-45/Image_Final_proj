"""Step 2: degraded RAVDESS (robustness benchmark).

Problem
    RAVDESS is filmed in a studio: even light, good camera, frontal face. A webcam is not, so 61.4% is an upper
    bound. This step measures how much the model loses under typical webcam problems; step 3 then tests whether
    restoration filters win it back.

Degradations (applied to the stored crop, before the model's crop and resize)
    dark          under-exposure: 1/10 of the light (exposure 0.1 in linear light = x0.35 on 8-bit values)
    color_cast    warm indoor light (tungsten): R x 1.0, G x 0.8, B x 0.55
    noise         sensor noise in low light: additive Gaussian, sigma = 15 grey levels
    low_res       face far from the camera: shrink to 48 px (face ~ 30 px wide) and enlarge back
    jpeg          strong compression (video call / streaming): JPEG quality 15

Each one is a plain function of the image, so the strength can be changed in one place (DEGRADATIONS below).
Change the condition name too when you change a strength, otherwise the old cached result is reused.

Run:     python image_processing/step2_degradation.py                 (every 3rd frame, ~2-5 min per condition)
Output:  image_processing/results/step2_degradation.md / .json / _examples.png
"""
import argparse
import os

import cv2
import numpy as np

import common


# ----------------------------------------------------------------------------------------------------------------
# Image operations (RGB uint8 in, RGB uint8 out, same size)
# ----------------------------------------------------------------------------------------------------------------
def darken(rgb: np.ndarray, exposure: float = 0.1, gamma: float = 2.2) -> np.ndarray:
    """Under-exposure: scale the light in linear space, i.e. decode the sRGB-like gamma, multiply, encode again.
    (This equals multiplying the 8-bit values by exposure ** (1 / gamma); the 8-bit rounding loses dark detail.)"""
    linear = (np.arange(256) / 255.0) ** gamma
    lut = np.clip(255.0 * (linear * exposure) ** (1.0 / gamma) + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(rgb, lut)


def color_cast(rgb: np.ndarray, gains=(1.0, 0.8, 0.55)) -> np.ndarray:
    """Coloured light: multiply the R, G, B channels by different gains."""
    return np.clip(rgb * np.float32(gains) + 0.5, 0, 255).astype(np.uint8)


def gaussian_noise(rgb: np.ndarray, seed: int, sigma: float = 15.0) -> np.ndarray:
    """Additive Gaussian noise; the seed (frame index) makes it the same every run."""
    noise = np.random.default_rng(seed).normal(0.0, sigma, rgb.shape)
    return np.clip(rgb + noise + 0.5, 0, 255).astype(np.uint8)


def low_resolution(rgb: np.ndarray, size: int = 48) -> np.ndarray:
    """Lose detail like a small face in the frame: shrink (area average) then enlarge back (bilinear)."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg_compression(rgb: np.ndarray, quality: int = 15) -> np.ndarray:
    """Blocking and ringing artefacts of strong JPEG compression."""
    encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# name -> transform (crop, frame index) -> crop. Used by steps 3 and 4 as well.
DEGRADATIONS = {
    "dark": lambda crop, i: darken(crop),
    "color_cast": lambda crop, i: color_cast(crop),
    "noise": lambda crop, i: gaussian_noise(crop, seed=i),
    "low_res": lambda crop, i: low_resolution(crop),
    "jpeg": lambda crop, i: jpeg_compression(crop),
}


def condition_name(degradation: str) -> str:
    """Cache / report name of a degraded condition (shared with steps 3-4 so the model is not run twice)."""
    return "degraded_" + degradation


# ----------------------------------------------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=common.DEFAULT_DATA_DIR)
    parser.add_argument("--every", type=int, default=3, help="use every n-th frame (3 = 5 fps)")
    parser.add_argument("--degradations", nargs="*", default=list(DEGRADATIONS), choices=list(DEGRADATIONS))
    args = parser.parse_args()

    frames = common.load_ravdess(args.data, args.every)
    model = common.load_model()
    probs = {"baseline": common.predict_condition(frames, model, "baseline")}
    rows = [common.Comparison("baseline", note="clean RAVDESS")]
    for name in args.degradations:
        probs[condition_name(name)] = common.predict_condition(frames, model, condition_name(name), DEGRADATIONS[name])
        rows.append(common.Comparison(condition_name(name), "baseline", "loss caused by " + name))

    crop = frames.load_crop(0)
    common.save_example_grid(
        os.path.join(common.RESULTS_DIR, "step2_degradation_examples.png"),
        [[("clean", common.to_model_view(crop, frames.stored_scale))]
         + [(name, common.to_model_view(DEGRADATIONS[name](crop, 0), frames.stored_scale))
            for name in args.degradations]])

    table_lines, data = common.comparison_report(frames, probs, rows)
    common.write_report(
        "step2_degradation",
        "Step 2: degraded RAVDESS",
        ["%d frames (%s). Example crops: step2_degradation_examples.png" % (len(frames), frames.tag)],
        [("Result", table_lines), ("Clip recall per class", common.recall_table(frames, probs, list(probs)))],
        data)


if __name__ == "__main__":
    main()
