"""FER2025 step 0: build the fixed sample and measure the model on it with no image processing.

Every FER2025 sweep (fer2025_step1 ... step4) is compared against this accuracy.

Before:  download the 7 class tars into datasets/FER2025/ (see datasets/README.md)
Run:     python image_processing/fer2025_step0_baseline.py [--per-class 300]
Output:  datasets/FER2025/sample_<n>_per_class.npz, image_processing/results/fer2025_step0_baseline.md / .json
"""
import argparse
import os

import numpy as np

import fer2025_common as fc
from emotion.recognizer import EMOTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=fc.DEFAULT_PER_CLASS)
    args = parser.parse_args()

    if not os.path.exists(fc.sample_path(args.per_class)):
        fc.build_sample(args.per_class)
    sample = fc.Sample(args.per_class)
    probs = fc.run(sample, "baseline")
    recall = fc.recall_per_class(sample, probs)
    gray = sample.gray
    is75 = (sample.original_shapes == fc.IMAGE_SIZE).all(1)
    is350 = (sample.original_shapes == 350).all(1)
    shapes = {"75x75": int(is75.sum()), "350x350": int(is350.sum()), "other sizes": int((~is75 & ~is350).sum())}

    lines = ["| images | n | Accuracy |", "|---|---|---|",
             "| all | %s | %s |" % ("{:,}".format(len(sample)), fc.acc_cell(fc.score(sample, probs))),
             "| grayscale (FER2013 / CK+-like) | %s | %.1f%% |" % ("{:,}".format(gray.sum()),
                                                                  100 * fc.accuracy_on(sample, probs, gray)),
             "| colour (AffectNet / RAF-DB-like) | %s | %s |" % (
                 "{:,}".format((~gray).sum()),
                 "%.1f%%" % (100 * fc.accuracy_on(sample, probs, ~gray)) if (~gray).any() else "–")]
    recall_lines = ["| " + " | ".join(EMOTIONS) + " |", "|---" * len(EMOTIONS) + "|",
                    "| " + " | ".join("%.0f%%" % (100 * r) for r in recall) + " |"]
    fc.write_report(
        "fer2025_step0_baseline",
        "FER2025 step 0: baseline (no image processing)",
        ["Fixed random sample of FER2025: %d images per class, %s images (seed 0). %.0f%% grayscale. "
         "Original image sizes: %s (all resized to 75x75 for the experiments)." % (args.per_class, "{:,}".format(len(sample)), 100 * gray.mean(), shapes)],
        [("Result", lines), ("Recall per class", recall_lines)],
        {"accuracy": fc.accuracy(sample, probs), "recall": dict(zip(EMOTIONS, recall.tolist())),
         "n": len(sample), "gray_share": float(gray.mean()), "original_shapes": shapes})


if __name__ == "__main__":
    main()
