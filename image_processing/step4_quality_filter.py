"""Step 4: quality filter - detect which crops are bad, and restore only those.

Problem
    Step 3 applies a filter to EVERY crop. A filter that helps a bad crop can hurt a good one (on real RAVDESS,
    non-local means on clean crops cost -6.8 pp clip F1). A webcam stream is mostly fine, so restoring every frame
    mostly damages good frames.

Method
    1. Measure each crop with 5 no-reference quality scores (pure image processing: no emotion labels, no model):
           problem      score                                                    bad when
           dark         brightness: mean of max(R, G, B) (HSV value)             low
           color_cast   distance of the mean chromaticity (r, g) from clean      high
           noise        noise sigma, Immerkaer's fast estimate (1996)            high
           jpeg         8x8 blockiness: edges on the block grid / all edges      high
           low_res      sharpness: Laplacian variance / image variance (log)     low
       Each score is built to react to its own problem only: chromaticity and normalised sharpness do not change
       when the image just gets darker, and max(R, G, B) barely changes under a warm colour cast.
    2. Calibrate one threshold per score on CLEAN crops: a crop is flagged when it is worse than 99% of clean
       crops (PERCENTILE). Only clean images are used, so no labels and no degraded examples are needed.
    3. Restore a crop only for the problems it is flagged for, with step 3's filter for that problem (FIXES).

Experiment
    Mixed set: each clip gets one condition, kept for the whole clip like a real camera: clean (50% of clips) or
    one of step 2's 5 degradations (10% each). Compared on the same frames:
        none      no processing
        fix_all   every filter on every crop (= step 3 used blindly)
        filter    quality filter (this step), every detected problem fixed
        filter_helpful   quality filter, only the problems whose fix helped in step 3 (FIXES_THAT_HELPED)
        oracle    the right filter for the true problem (upper bound of any detector)
    Plus the same on fully clean crops (harm check) and how often each problem is detected.

Run:     python image_processing/step4_quality_filter.py           (every 3rd frame, reuses steps 2-3 functions)
Output:  image_processing/results/step4_quality_filter.md / .json / _examples.png
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List

import cv2
import numpy as np

import common
from step2_degradation import DEGRADATIONS
from step3_restoration import RESTORATIONS

PROBLEMS = ["dark", "color_cast", "noise", "jpeg", "low_res"]  # same names as step 2's degradations
FIXES = {  # problem -> step 3 restoration (CLAHE was better than auto_gamma for dark crops in step 3)
    "color_cast": "gray_world",
    "dark": "clahe",
    "noise": "denoise",
    "jpeg": "deblock",
    "low_res": "unsharp",
}  # applied in this order when a crop has several problems
# Problems whose fix won accuracy back in step 3 (Actor 1-4 run): the "filter_helpful" variant fixes only these and
# leaves crops flagged for noise / color_cast untouched, because denoise and gray-world lost accuracy there.
FIXES_THAT_HELPED = ["dark", "jpeg", "low_res"]
PERCENTILE = 99.0  # a crop is flagged when it is worse than this share of clean crops
CLEAN_SHARE = 0.5  # share of clips kept clean in the mixed set


# ----------------------------------------------------------------------------------------------------------------
# Quality scores (RGB uint8 crop -> numbers)
# ----------------------------------------------------------------------------------------------------------------
NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


def noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast noise estimate: the kernel cancels smooth image structure and keeps pixel noise."""
    h, w = gray.shape
    response = cv2.filter2D(gray.astype(np.float64), -1, NOISE_KERNEL)[1:-1, 1:-1]
    return float(np.abs(response).sum() * np.sqrt(np.pi / 2) / (6.0 * (w - 2) * (h - 2)))


def blockiness(gray: np.ndarray, block: int = 8) -> float:
    """How much stronger the edges on an 8x8 grid are than edges elsewhere (1 = no blocks).
    The grid offset of a real stream is unknown, so the strongest of the 8 offsets is used."""
    gray = gray.astype(np.float64)

    def along(diff: np.ndarray) -> float:  # diff[:, j] = pixel j+1 - pixel j
        columns = np.arange(diff.shape[1]) + 1
        mean_all = diff.mean() + 1e-6
        return max(diff[:, (columns - offset) % block == 0].mean() / mean_all for offset in range(block))

    return (along(np.abs(np.diff(gray, axis=1))) + along(np.abs(np.diff(gray, axis=0)).T)) / 2


def measure(rgb: np.ndarray) -> np.ndarray:
    """[brightness, chromaticity r, chromaticity g, noise sigma, blockiness, log sharpness] of one crop."""
    pixels = rgb.reshape(-1, 3).astype(np.float64)
    brightness = pixels.max(1).mean()  # HSV value
    chroma = pixels.sum(0) / max(pixels.sum(), 1e-6)  # (r, g, b) / (r + g + b): unchanged by brightness
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var() / (gray.var() + 1e-6)  # unchanged by contrast
    return np.array([brightness, chroma[0], chroma[1], noise_sigma(gray), blockiness(gray),
                     np.log(sharpness + 1e-9)])


class QualityFilter:
    """Turns measurements into one 'badness' per problem (higher = worse) and flags the bad ones."""

    def __init__(self, clean_measures: np.ndarray, percentile: float = PERCENTILE):
        self.usual_rg = np.median(clean_measures[:, 1:3], axis=0)  # typical chromaticity of a clean crop
        self.thresholds = np.percentile(self.badness(clean_measures), percentile, axis=0)

    def badness(self, m: np.ndarray) -> np.ndarray:
        """(n, 6) measurements -> (n, 5) badness in PROBLEMS order."""
        return np.stack([
            -m[:, 0],  # dark: low brightness
            np.hypot(m[:, 1] - self.usual_rg[0], m[:, 2] - self.usual_rg[1]),  # color_cast: far from usual colour
            m[:, 3],  # noise: high sigma
            m[:, 4],  # jpeg: high blockiness
            -m[:, 5],  # low_res: low sharpness
        ], axis=1)

    def flags(self, m: np.ndarray) -> np.ndarray:
        """(n, 6) measurements -> (n, 5) booleans: which problems each crop has."""
        return self.badness(m) > self.thresholds


def restore(rgb: np.ndarray, problems: List[str]) -> np.ndarray:
    """Apply the fix of every problem found, in FIXES order. Non-local means is not run twice:
    the stronger noise fix also removes JPEG blocks."""
    for problem in FIXES:
        if problem in problems and not (problem == "jpeg" and "noise" in problems):
            rgb = RESTORATIONS[FIXES[problem]](rgb)
    return rgb


# ----------------------------------------------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------------------------------------------
def clip_conditions(frames: common.RavdessFrames, clean_share: float) -> np.ndarray:
    """One condition per clip ("clean" or a degradation), random but fixed."""
    rng = np.random.default_rng(0)
    n_clips = frames.clip.max() + 1
    degraded = rng.choice(PROBLEMS, n_clips)
    return np.where(rng.random(n_clips) < clean_share, "clean", degraded)


def measure_all(frames: common.RavdessFrames, transform: common.Transform, name: str) -> np.ndarray:
    """Measurements of every crop after `transform`, cached like the model outputs."""
    cache_file = os.path.join(common.CACHE_DIR, "%s_%s_measures.npy" % (name, frames.tag))
    if os.path.exists(cache_file):
        return np.load(cache_file)
    with ThreadPoolExecutor(8) as pool:
        m = np.array(list(pool.map(lambda i: measure(transform(frames.load_crop(i), i)), range(len(frames)))))
    os.makedirs(common.CACHE_DIR, exist_ok=True)
    np.save(cache_file, m)
    return m


def detection_table(conditions: np.ndarray, flags: np.ndarray) -> List[str]:
    """% of crops flagged for each problem, by true condition (diagonal = detected, 'clean' row = false alarms)."""
    lines = ["| true condition | crops | " + " | ".join("flagged " + p for p in PROBLEMS) + " | left untouched |",
             "|---|---|" + "---|" * (len(PROBLEMS) + 1)]
    for condition in ["clean"] + PROBLEMS:
        sel = conditions == condition
        if sel.any():
            rates = ["%.0f%%" % (100 * flags[sel, k].mean()) for k in range(len(PROBLEMS))]
            lines.append("| %s | %d | %s | %.0f%% |" % (condition, sel.sum(), " | ".join(rates),
                                                         100 * (~flags[sel].any(1)).mean()))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=common.DEFAULT_DATA_DIR)
    parser.add_argument("--every", type=int, default=3, help="use every n-th frame (3 = 5 fps)")
    parser.add_argument("--percentile", type=float, default=PERCENTILE)
    parser.add_argument("--clean-share", type=float, default=CLEAN_SHARE)
    args = parser.parse_args()

    frames = common.load_ravdess(args.data, args.every)
    model = common.load_model()
    mix = "mixed%d" % round(100 * args.clean_share)  # prefix of every cache name of this mixed set
    tag = "p%g" % args.percentile

    # 1) the mixed set: true condition of every frame, and the degraded crop
    condition = clip_conditions(frames, args.clean_share)[frames.clip]

    def degrade(crop, i):
        return DEGRADATIONS[condition[i]](crop, i) if condition[i] != "clean" else crop

    # 2) quality scores, thresholds from clean crops, flags
    clean_m = measure_all(frames, common.identity, "clean")
    mixed_m = measure_all(frames, degrade, mix)
    quality = QualityFilter(clean_m, args.percentile)
    clean_flags, mixed_flags = quality.flags(clean_m), quality.flags(mixed_m)
    found = lambda flags, i: [p for k, p in enumerate(PROBLEMS) if flags[i, k]]  # noqa: E731
    helpful = lambda flags, i: [p for p in found(flags, i) if p in FIXES_THAT_HELPED]  # noqa: E731

    # 3) model on every condition
    run = lambda name, transform: common.predict_condition(frames, model, name, transform)  # noqa: E731
    probs = {
        "baseline": run("baseline", common.identity),
        "clean+fix_all": run("clean+fix_all", lambda c, i: restore(c, PROBLEMS)),
        "clean+filter": run("clean+filter_" + tag, lambda c, i: restore(c, found(clean_flags, i))),
        "mixed": run(mix, degrade),
        "mixed+fix_all": run(mix + "+fix_all", lambda c, i: restore(degrade(c, i), PROBLEMS)),
        "mixed+filter": run(mix + "+filter_" + tag, lambda c, i: restore(degrade(c, i), found(mixed_flags, i))),
        "mixed+filter_helpful": run(mix + "+filter_helpful_" + tag,
                                    lambda c, i: restore(degrade(c, i), helpful(mixed_flags, i))),
        "mixed+oracle": run(mix + "+oracle", lambda c, i: restore(degrade(c, i), [condition[i]])),
    }

    mixed_rows, mixed_data = common.comparison_report(frames, probs, [
        common.Comparison("mixed", note="no processing"),
        common.Comparison("mixed+fix_all", "mixed", "every filter on every crop"),
        common.Comparison("mixed+filter", "mixed", "main result: quality filter"),
        common.Comparison("mixed+filter", "mixed+fix_all", "filter vs processing everything"),
        common.Comparison("mixed+filter_helpful", "mixed", "filter, only fixes that helped in step 3"),
        common.Comparison("mixed+oracle", "mixed", "upper bound: true problem known"),
    ])
    clean_rows, clean_data = common.comparison_report(frames, probs, [
        common.Comparison("baseline", note="clean crops"),
        common.Comparison("clean+fix_all", "baseline", "harm of processing every clean crop"),
        common.Comparison("clean+filter", "baseline", "harm of the quality filter"),
    ])
    threshold_lines = ["| problem | fix | threshold (badness) |", "|---|---|---|"] + [
        "| %s | %s | %.3g |" % (p, FIXES[p], quality.thresholds[k]) for k, p in enumerate(PROBLEMS)]

    # example: one frame per true condition, as degraded and after the filter
    examples = []
    for c in ["clean"] + PROBLEMS:
        i = int(np.where(condition == c)[0][len(np.where(condition == c)[0]) // 2])
        bad = degrade(frames.load_crop(i), i)
        flagged = found(mixed_flags, i)
        examples.append([(c, common.to_model_view(bad, frames.stored_scale)),
                         ("flagged: " + (",".join(flagged) or "none"),
                          common.to_model_view(restore(bad, flagged), frames.stored_scale))])
    common.save_example_grid(os.path.join(common.RESULTS_DIR, "step4_quality_filter_examples.png"), examples)

    common.write_report(
        "step4_quality_filter",
        "Step 4: quality filter (restore only bad crops)",
        ["%d frames (%s). Mixed set: %d%% of clips clean, the rest split over %s. Thresholds = %g th percentile "
         "of clean crops. Crops processed by the filter: %.0f%% of the mixed set, %.0f%% of clean crops."
         % (len(frames), frames.tag, 100 * args.clean_share, ", ".join(PROBLEMS), args.percentile,
            100 * mixed_flags.any(1).mean(), 100 * clean_flags.any(1).mean()),
         "Examples (degraded crop / after the filter): step4_quality_filter_examples.png"],
        [("Mixed set", mixed_rows), ("Clean crops (harm check)", clean_rows),
         ("Detection", detection_table(condition, mixed_flags)), ("Thresholds", threshold_lines),
         ("Clip recall per class", common.recall_table(frames, probs, list(probs)))],
        {"mixed": mixed_data, "clean": clean_data,
         "thresholds": dict(zip(PROBLEMS, quality.thresholds.tolist())),
         "share_processed": {"mixed": float(mixed_flags.any(1).mean()), "clean": float(clean_flags.any(1).mean())}})


if __name__ == "__main__":
    main()
