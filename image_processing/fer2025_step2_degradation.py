"""FER2025 step 2: how much accuracy each webcam problem costs, as a function of its strength.

Same 5 degradations as step2_degradation.py (same functions), each swept from mild to severe on the 75x75 images:
    dark        exposure (share of the light kept, in linear light)
    color_cast  strength s: R, G, B gains = 1, 1 - 0.2 s, 1 - 0.45 s   (s = 1 is step 2's warm tungsten cast)
    noise       Gaussian sigma (grey levels)
    low_res     side in pixels the 75x75 image is shrunk to before it is enlarged back
    jpeg        JPEG quality

DEFAULT is the strength used as "the degraded set" by the FER2025 steps 1, 3 and 4. It is step 2's RAVDESS value,
except low_res: 48 px out of a 320 px RAVDESS crop leaves the face ~37 px wide in the model's view, which is
about 12 px out of a 75 px FER2025 crop.

Run:     python image_processing/fer2025_step2_degradation.py
Output:  image_processing/results/fer2025_step2_degradation.md / .json / _examples.png
"""
import os

import numpy as np

import fer2025_common as fc
from step2_degradation import color_cast, darken, gaussian_noise, jpeg_compression, low_resolution

# degradation -> (parameter name, values from mild to severe, function(value) -> transform)
SWEEPS = {
    "dark": ("exposure", [0.5, 0.3, 0.2, 0.1, 0.05, 0.02], lambda v: lambda im, i: darken(im, exposure=v)),
    "color_cast": ("strength", [0.25, 0.5, 0.75, 1.0, 1.5],
                   lambda v: lambda im, i: color_cast(im, gains=(1.0, 1 - 0.2 * v, 1 - 0.45 * v))),
    "noise": ("sigma", [5, 10, 15, 20, 30, 40], lambda v: lambda im, i: gaussian_noise(im, seed=i, sigma=v)),
    "low_res": ("size (px)", [48, 32, 24, 16, 12, 8], lambda v: lambda im, i: low_resolution(im, size=v)),
    "jpeg": ("quality", [50, 30, 20, 15, 10, 5], lambda v: lambda im, i: jpeg_compression(im, quality=v)),
}
DEFAULT = {"dark": 0.1, "color_cast": 1.0, "noise": 15, "low_res": 12, "jpeg": 15}


def degraded_name(degradation: str, value=None) -> str:
    return "%s_%g" % (degradation, DEFAULT[degradation] if value is None else value)


def degrade(degradation: str, value=None) -> fc.Transform:
    return SWEEPS[degradation][2](DEFAULT[degradation] if value is None else value)


def run_degraded(sample: fc.Sample, degradation: str, value=None) -> np.ndarray:
    """Model output on the degraded set (the default strength unless `value` is given)."""
    return fc.run(sample, degraded_name(degradation, value), degrade(degradation, value))


def main():
    sample = fc.Sample()
    clean = fc.run(sample, "baseline")
    sections, data = [], {"clean": fc.score(sample, clean), "default": DEFAULT}
    for degradation, (param, values, _) in SWEEPS.items():
        lines = ["| %s | Accuracy (degraded) | Δ vs clean (pp) |" % param, "|---|---|---|",
                 "| none (clean) | %s | – |" % fc.acc_cell(fc.score(sample, clean))]
        data[degradation] = {}
        for v in values:
            s = fc.score(sample, run_degraded(sample, degradation, v), clean)
            data[degradation][str(v)] = s
            label = ("**%g** (default)" if v == DEFAULT[degradation] else "%g") % v
            lines.append("| %s | %s | %+.1f |" % (label, fc.acc_cell(s), 100 * s["delta"]))
        sections.append((degradation, lines))

    i = int(np.argmax(sample.labels == 3))  # first happy face
    fc.save_examples(os.path.join(fc.RESULTS_DIR, "fer2025_step2_degradation_examples.png"),
                     [[("clean", sample.images[i])] + [("%s %g" % (d, v), SWEEPS[d][2](v)(sample.images[i], i))
                                                       for v in SWEEPS[d][1]] for d in SWEEPS])
    fc.write_report(
        "fer2025_step2_degradation",
        "FER2025 step 2: accuracy vs. strength of each degradation",
        ["%s images (%s), every image degraded (Affected = 100%%). Bold = the strength used as the degraded set "
         "in steps 1, 3 and 4. Examples: fer2025_step2_degradation_examples.png" % ("{:,}".format(len(sample)),
                                                                                    sample.tag)],
        sections, data)


if __name__ == "__main__":
    main()
