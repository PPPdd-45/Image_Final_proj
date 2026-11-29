"""Step 3: photometric restoration of the degraded crops from step 2 (applied to EVERY crop).

Each restoration targets one degradation (PLAN below):

    degradation   restoration     idea
    dark          auto_gamma      gamma curve on the L channel of CIELAB chosen so that the mean lightness
                                  becomes mid-grey: brings the global brightness back, colours untouched
    dark          clahe           CLAHE on the L channel: stretches LOCAL contrast (brows, eyes) but does not
                                  lift the overall brightness much - compare with auto_gamma
    color_cast    gray_world      grey-world white balance: assume the average colour of the image is grey and
                                  scale R, G, B so that their means become equal. Weak point: a face crop is mostly
                                  skin, which is not grey, so it also pushes normal skin towards blue
    noise         denoise         non-local means (strength 10): averages similar patches, keeps edges
    jpeg          deblock         the same filter, weaker (strength 5): smooths 8x8 block edges and ringing
    low_res       unsharp         unsharp mask: boosts the edges that the blur weakened (lost detail cannot
                                  come back, so expect a small gain at most)

Two questions per restoration:
    1. Does it win back accuracy on its degradation?   restored vs degraded (paired bootstrap)
       "recovered" = (restored - degraded) / (clean - degraded): 100% = all of the loss won back
    2. Does it hurt clean images?                      clean + restoration vs baseline
       A filter that hurts clean images cannot be switched on all the time in the webcam app;
       step 4 therefore applies each filter only to the crops that are detected as bad.

Run:     python image_processing/step3_restoration.py              (every 3rd frame; reuses the step 2 cache)
         python image_processing/step3_restoration.py --full-grid  (every restoration on every degradation)
Output:  image_processing/results/step3_restoration.md / .json / _examples.png
"""
import argparse
import os

import cv2
import numpy as np

import common
from step2_degradation import DEGRADATIONS, condition_name as degraded_name


# ----------------------------------------------------------------------------------------------------------------
# Image operations (RGB uint8 in, RGB uint8 out, same size)
# ----------------------------------------------------------------------------------------------------------------
def clahe_lightness(rgb: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation on lightness only.

    The image is split into tiles x tiles regions, each with its own histogram equalisation (adaptive); the
    histogram is clipped at clip_limit before equalising so that noise is not amplified (contrast limited)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def auto_gamma(rgb: np.ndarray, target: float = 0.5) -> np.ndarray:
    """Gamma on lightness so that the mean L becomes `target` (0..1): mean ** gamma = target."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    mean = np.clip(lab[:, :, 0].mean() / 255.0, 0.01, 0.99)
    gamma = np.log(target) / np.log(mean)
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** gamma + 0.5, 0, 255).astype(np.uint8)
    lab[:, :, 0] = cv2.LUT(lab[:, :, 0], lut)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gray_world(rgb: np.ndarray) -> np.ndarray:
    """Grey-world white balance: scale each channel so that its mean equals the mean of the three channels."""
    means = rgb.reshape(-1, 3).mean(0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(rgb * gains.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)


def denoise(rgb: np.ndarray, strength: float = 10.0) -> np.ndarray:
    """Non-local means denoising (OpenCV works in BGR, so convert around it)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h=strength, hColor=strength, templateWindowSize=7,
                                          searchWindowSize=21)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def unsharp_mask(rgb: np.ndarray, sigma: float = 3.0, amount: float = 1.0) -> np.ndarray:
    """sharp = image + amount * (image - blurred image)."""
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigma)
    return cv2.addWeighted(rgb, 1.0 + amount, blurred, -amount, 0)


RESTORATIONS = {
    "auto_gamma": auto_gamma,
    "clahe": clahe_lightness,
    "gray_world": gray_world,
    "denoise": denoise,
    "deblock": lambda rgb: denoise(rgb, strength=5.0),
    "unsharp": unsharp_mask,
}

# (degradation from step 2, restoration aimed at it). Step 4 uses the same pairs.
PLAN = [
    ("dark", "auto_gamma"),
    ("dark", "clahe"),
    ("color_cast", "gray_world"),
    ("noise", "denoise"),
    ("jpeg", "deblock"),
    ("low_res", "unsharp"),
]


def restored_transform(degradation: str, restoration: str) -> common.Transform:
    """Degrade (or not, for "clean") then restore."""
    degrade = DEGRADATIONS.get(degradation, common.identity)
    restore = RESTORATIONS[restoration]
    return lambda crop, i: restore(degrade(crop, i))


# ----------------------------------------------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------------------------------------------
def recovery_table(frames, probs, pairs):
    lines = ["| degradation | restoration | clean | degraded | restored | recovered |", "|---|---|---|---|---|---|"]
    clean = common.summarize(frames, probs["baseline"])["clip_macro_f1"]
    for degradation, restoration in pairs:
        bad = common.summarize(frames, probs[degraded_name(degradation)])["clip_macro_f1"]
        fixed = common.summarize(frames, probs["%s+%s" % (degradation, restoration)])["clip_macro_f1"]
        loss = clean - bad
        recovered = "%.0f%%" % (100 * (fixed - bad) / loss) if loss > 0.005 else "– (no loss to recover)"
        lines.append("| %s | %s | %s | %s | %s | %s |" % (degradation, restoration, common.pct(clean), common.pct(bad),
                                                          common.pct(fixed), recovered))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=common.DEFAULT_DATA_DIR)
    parser.add_argument("--every", type=int, default=3, help="use every n-th frame (must match step 2 to reuse it)")
    parser.add_argument("--full-grid", action="store_true", help="every restoration on every degradation")
    args = parser.parse_args()

    pairs = [(d, r) for d in DEGRADATIONS for r in RESTORATIONS] if args.full_grid else PLAN
    restorations = sorted({r for _, r in pairs}, key=list(RESTORATIONS).index)
    frames = common.load_ravdess(args.data, args.every)
    model = common.load_model()

    probs = {"baseline": common.predict_condition(frames, model, "baseline")}
    for degradation in sorted({d for d, _ in pairs}, key=list(DEGRADATIONS).index):
        probs[degraded_name(degradation)] = common.predict_condition(
            frames, model, degraded_name(degradation), DEGRADATIONS[degradation])

    fix_rows, harm_rows = [], []
    for degradation, restoration in pairs:
        name = "%s+%s" % (degradation, restoration)
        probs[name] = common.predict_condition(frames, model, name, restored_transform(degradation, restoration))
        fix_rows.append(common.Comparison(name, degraded_name(degradation), "does it win back accuracy?"))
    for restoration in restorations:
        name = "clean+" + restoration
        probs[name] = common.predict_condition(frames, model, name, restored_transform("clean", restoration))
        harm_rows.append(common.Comparison(name, "baseline", "does it hurt clean images?"))

    fix_lines, fix_data = common.comparison_report(frames, probs, fix_rows)
    harm_lines, harm_data = common.comparison_report(frames, probs, harm_rows)

    crop = frames.load_crop(0)
    view = lambda img: common.to_model_view(img, frames.stored_scale)  # noqa: E731
    common.save_example_grid(
        os.path.join(common.RESULTS_DIR, "step3_restoration_examples.png"),
        [[("clean", view(crop)), (degradation, view(DEGRADATIONS[degradation](crop, 0))),
          ("+" + restoration, view(restored_transform(degradation, restoration)(crop, 0)))]
         for degradation, restoration in pairs])

    common.write_report(
        "step3_restoration",
        "Step 3: restoration of degraded crops (every crop processed)",
        ["%d frames (%s). Example crops: step3_restoration_examples.png" % (len(frames), frames.tag)],
        [("Recovery", recovery_table(frames, probs, pairs)),
         ("Restored vs degraded", fix_lines),
         ("Harm check on clean images", harm_lines),
         ("Clip recall per class", common.recall_table(frames, probs, list(probs)))],
        {"restored_vs_degraded": fix_data, "clean_harm_check": harm_data})


if __name__ == "__main__":
    main()
