"""FER2025 step 1: resampling the 75x75 face to the model's 224x224 (the FER2025 version of step 1).

Step 1 on RAVDESS is about SHRINKING a large face from a video frame (aliasing). FER2025 images are already 75x75
face crops, so here the face is ENLARGED about 3x. What can go wrong is the opposite: blocky pixels (nearest),
overshoot / ringing at edges (cubic, Lanczos), and JPEG blocks of the 75 px source being magnified.
The sweep:
    interpolation   nearest, linear, cubic, area (= what emotion/recognizer.py does today), lanczos4
    pre-blur        Gaussian low-pass (sigma in source pixels) before a linear enlargement: smooths the JPEG blocks
                    and pixel steps of the source, at the cost of some detail

Run on the clean sample and on the low-resolution set of step 2 (DEFAULT["low_res"]), where the source is poorest.
Run:     python image_processing/fer2025_step1_resize.py
Output:  image_processing/results/fer2025_step1_resize.md / .json
"""
import cv2

import fer2025_common as fc
from fer2025_step2_degradation import DEFAULT, degrade, degraded_name, run_degraded

MODEL_SIZE = 224
INTERPOLATIONS = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC,
                  "area": cv2.INTER_AREA, "lanczos4": cv2.INTER_LANCZOS4}
BLUR_SIGMAS = [0.5, 1.0, 1.5]
CURRENT = "area"  # emotion/recognizer.py: cv2.resize(face, (224, 224), interpolation=cv2.INTER_AREA)


def resize(interpolation: str, blur: float = 0.0) -> fc.Transform:
    def transform(rgb, i):
        if blur > 0:
            rgb = cv2.GaussianBlur(rgb, (0, 0), blur)
        return cv2.resize(rgb, (MODEL_SIZE, MODEL_SIZE), interpolation=INTERPOLATIONS[interpolation])
    return transform


SETTINGS = [(m, 0.0) for m in INTERPOLATIONS] + [("linear", s) for s in BLUR_SIGMAS]


def setting_name(method: str, blur: float) -> str:
    return "resize_%s" % method + ("_blur%g" % blur if blur else "")


def main():
    sample = fc.Sample()
    low = degraded_name("low_res")
    ref = {"clean": fc.run(sample, "baseline"), "low_res": run_degraded(sample, "low_res")}
    results = {}
    for method, blur in SETTINGS:
        name = setting_name(method, blur)
        clean = fc.run(sample, name, resize(method, blur))
        bad = fc.run(sample, low + "+" + name, lambda im, i, t=resize(method, blur): t(degrade("low_res")(im, i), i))
        results[name] = {"clean": fc.score(sample, clean, ref["clean"]), "low_res": fc.score(sample, bad, ref["low_res"])}

    best = max(results, key=lambda n: results[n]["clean"]["accuracy"] + results[n]["low_res"]["accuracy"])
    lines = ["| resize 75 → 224 | pre-blur σ | Affected | Accuracy (clean) | Accuracy (low_res %d px) |" % DEFAULT["low_res"],
             "|---|---|---|---|---|"]
    for method, blur in SETTINGS:
        name = setting_name(method, blur)
        r = results[name]
        label = method + (" (current)" if name == setting_name(CURRENT, 0) else "")
        lines.append("| %s | %s | all | %s | %s |" % (label, "%g" % blur if blur else "–",
                                                     fc.acc_cell(r["clean"], name == best),
                                                     fc.acc_cell(r["low_res"], name == best)))
    fc.write_report(
        "fer2025_step1_resize",
        "FER2025 step 1: interpolation used to enlarge the 75x75 face to 224x224",
        ["%s images (%s). Every image is resized, so Affected = all. `*` compares with the current resize "
         "(INTER_AREA). Bold = best mean of the two accuracy columns." % ("{:,}".format(len(sample)), sample.tag)],
        [("Result", lines)], {"results": results, "best": best})


if __name__ == "__main__":
    main()
