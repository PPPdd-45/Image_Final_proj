"""FER2025 step 3: restoration filters applied to EVERY image, sweeping each filter's parameter.

Same filters as step3_restoration.py (same functions).
CLAHE note: OpenCV turns the clip limit into int(max(clip * tile pixels / 256, 1)). With 8x8 tiles of a 75 px image
(~100 pixels each) every clip limit below 5 is the same operation, so the clip limit is swept with 4x4 tiles. Each one is run on the clean sample (harm check) and on the
degraded set it is aimed at (step 2's DEFAULT strength):
    degradation  restoration  parameter swept
    dark         clahe        clip limit, tile grid (tiles x tiles regions of the 75 px image)
    dark         auto_gamma   target mean lightness
    color_cast   gray_world   strength alpha: gains ** alpha (0 = off, 1 = full grey-world)
    noise        denoise      non-local means strength h
    jpeg         deblock      non-local means strength h (same filter, aimed at block edges)
    low_res      unsharp      Gaussian sigma (75 px image) and amount

recovered = (restored - degraded) / (clean - degraded) on the degraded set: 100% = the whole loss won back.
The best value of each filter on its degraded set is written to the json; fer2025_step4 uses it.

Run:     python image_processing/fer2025_step3_restoration.py
Output:  image_processing/results/fer2025_step3_restoration.md / .json / _examples.png
"""
import os

import numpy as np

import fer2025_common as fc
from fer2025_step2_degradation import DEFAULT, degrade, degraded_name, run_degraded
from step3_restoration import auto_gamma, clahe_lightness, denoise, unsharp_mask


def partial_gray_world(rgb: np.ndarray, alpha: float) -> np.ndarray:
    """Grey-world white balance with the gains raised to alpha (alpha = 1 is step 3's gray_world)."""
    means = rgb.reshape(-1, 3).mean(0)
    gains = (means.mean() / np.maximum(means, 1e-6)) ** alpha
    return np.clip(rgb * gains.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)


# restoration -> (degradation it targets, parameter header, [(label, cache key, function rgb -> rgb)])
SWEEPS = {
    "clahe": ("dark", "clip limit, tiles", [
        ("%g, %dx%d" % (c, t, t), "clahe_c%g_t%d" % (c, t),
         (lambda c, t: lambda rgb: clahe_lightness(rgb, clip_limit=c, tiles=t))(c, t))
        for c, t in [(2, 8), (8, 8), (2, 2), (2, 4), (4, 4), (8, 4), (16, 4)]]),
    "auto_gamma": ("dark", "target lightness", [
        ("%g" % v, "gamma_t%g" % v, (lambda v: lambda rgb: auto_gamma(rgb, target=v))(v))
        for v in [0.3, 0.4, 0.5, 0.6]]),
    "gray_world": ("color_cast", "strength alpha", [
        ("%g" % a, "grayworld_a%g" % a, (lambda a: lambda rgb: partial_gray_world(rgb, a))(a))
        for a in [0.25, 0.5, 0.75, 1.0]]),
    "denoise": ("noise", "h", [
        ("%g" % h, "nlm_h%g" % h, (lambda h: lambda rgb: denoise(rgb, strength=h))(h))
        for h in [3, 5, 7, 10, 15]]),
    "deblock": ("jpeg", "h", [
        ("%g" % h, "nlm_h%g" % h, (lambda h: lambda rgb: denoise(rgb, strength=h))(h))
        for h in [3, 5, 7, 10]]),
    "unsharp": ("low_res", "sigma, amount", [
        ("%g, %g" % (s, a), "unsharp_s%g_a%g" % (s, a),
         (lambda s, a: lambda rgb: unsharp_mask(rgb, sigma=s, amount=a))(s, a))
        for s, a in [(1, 0.5), (1, 1), (1, 2), (2, 0.5), (2, 1), (2, 2)]]),
}


def setting(restoration: str, key: str):
    """(label, key, function) of one parameter setting."""
    return next(s for s in SWEEPS[restoration][2] if s[1] == key)


def run_restored(sample: fc.Sample, condition: str, key: str, fn) -> np.ndarray:
    """Model output when `fn` is applied to every image of `condition` ("clean" or a degradation)."""
    if condition == "clean":
        return fc.run(sample, "clean+" + key, lambda im, i: fn(im))
    bad = degrade(condition)
    return fc.run(sample, degraded_name(condition) + "+" + key, lambda im, i: fn(bad(im, i)))


def main():
    sample = fc.Sample()
    clean = fc.run(sample, "baseline")
    sections, data = [], {}
    for restoration, (degradation, header, settings) in SWEEPS.items():
        bad = run_degraded(sample, degradation)
        a_clean, a_bad = fc.accuracy(sample, clean), fc.accuracy(sample, bad)
        rows = []
        for label, key, fn in settings:
            s_clean = fc.score(sample, run_restored(sample, "clean", key, fn), clean)
            s_bad = fc.score(sample, run_restored(sample, degradation, key, fn), bad)
            loss = a_clean - a_bad
            s_bad["recovered"] = (s_bad["accuracy"] - a_bad) / loss if loss > 0.005 else None
            rows.append((label, key, s_clean, s_bad))
        best_mean = max(rows, key=lambda r: r[2]["accuracy"] + r[3]["accuracy"])[1]
        best_bad = max(rows, key=lambda r: (r[3]["accuracy"], r[2]["accuracy"]))[1]
        data[restoration] = {"degradation": degradation, "degraded_set": degraded_name(degradation),
                             "best_for_degraded": best_bad, "best_mean": best_mean,
                             "none": {"clean": a_clean, "degraded": a_bad},
                             "settings": {key: {"label": label, "clean": sc, "degraded": sb}
                                          for label, key, sc, sb in rows}}
        dname = "%s %g" % (degradation, DEFAULT[degradation])
        lines = ["| %s | Affected | Accuracy (clean) | Accuracy (degraded: %s) | recovered |" % (header, dname),
                 "|---|---|---|---|---|",
                 "| none | 0 (0%%) | %.1f%% | %.1f%% | – |" % (100 * a_clean, 100 * a_bad)]
        for label, key, sc, sb in rows:
            rec = "%.0f%%" % (100 * sb["recovered"]) if sb["recovered"] is not None else "– (no loss)"
            lines.append("| %s | all | %s | %s | %s |" % (label, fc.acc_cell(sc, key == best_mean),
                                                         fc.acc_cell(sb, key == best_mean), rec))
        lines += ["", "Best on the degraded set (used by step 4): **%s**" % setting(restoration, best_bad)[0]]
        sections.append(("%s (for %s)" % (restoration, degradation), lines))

    i = int(np.argmax(sample.labels == 3))
    examples = []
    for restoration, (degradation, _, settings) in SWEEPS.items():
        bad = degrade(degradation)(sample.images[i], i)
        examples.append([(degradation, bad)] + [("%s %s" % (restoration, label), fn(bad)) for label, _, fn in settings])
    fc.save_examples(os.path.join(fc.RESULTS_DIR, "fer2025_step3_restoration_examples.png"), examples)

    fc.write_report(
        "fer2025_step3_restoration",
        "FER2025 step 3: restoration filters on every image, parameter sweep",
        ["%s images (%s). Each filter is applied to every image (Affected = all) of the clean sample and of the "
         "degraded set it targets. `*` compares with the same images without the filter. Bold = best mean of the "
         "two accuracy columns. Examples: fer2025_step3_restoration_examples.png"
         % ("{:,}".format(len(sample)), sample.tag)],
        sections, data)


if __name__ == "__main__":
    main()
