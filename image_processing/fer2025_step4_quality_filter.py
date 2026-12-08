"""FER2025 step 4: quality filter - restore only the images detected as bad, sweeping the detection threshold.

Same quality scores as step4_quality_filter.py (measure()), in natural units:
    problem     score                                              flagged when    fix (best setting of step 3)
    dark        brightness: mean of max(R, G, B) / 255             below t         clahe or auto_gamma
    color_cast  distance of the mean chromaticity from clean       above t         gray_world
    noise       noise sigma (Immerkaer)                            above t         denoise
    jpeg        8x8 blockiness                                     above t         deblock
    low_res     sharpness: Laplacian variance / image variance     below t         unsharp

Part A, one table per problem (like the CLAHE-threshold table): for each threshold t, how many images are flagged
(Affected) and the accuracy, on the clean sample and on that problem's degraded set (step 2's DEFAULT strength).
Only the flagged images are restored; the others keep their original prediction (so no extra model runs: the
predictions of "every image restored" from step 3 are mixed with those of "no image restored").

Part B, all 5 detectors at once on a mixed set (as in step4_quality_filter.py: each image clean with probability 0.5,
otherwise one of the 5 degradations), sweeping the shared percentile: a score is flagged when it is worse than
that percentile of the clean images. Lower percentile = more images touched.

Run:     python image_processing/fer2025_step4_quality_filter.py      (after fer2025_step3_restoration.py)
Output:  image_processing/results/fer2025_step4_quality_filter.md / .json / _examples.png
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import fer2025_common as fc
from fer2025_step2_degradation import DEFAULT, degrade, degraded_name, run_degraded
from fer2025_step3_restoration import run_restored, setting
from step4_quality_filter import PROBLEMS, QualityFilter, measure

DARK_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8]  # brightness 0..1, as in the CLAHE table
PERCENTILES = [99.9, 99, 97.5, 95, 90, 80, 70]
CLEAN_SHARE = 0.5
CANDIDATE_FIXES = {"dark": ["clahe", "auto_gamma"], "color_cast": ["gray_world"], "noise": ["denoise"],
                   "jpeg": ["deblock"], "low_res": ["unsharp"]}
FIX_ORDER = ["color_cast", "dark", "noise", "jpeg", "low_res"]  # as step4_quality_filter.FIXES


def score_of(problem: str, m: np.ndarray, usual_rg: np.ndarray) -> np.ndarray:
    """Quality score of each image in natural units (see the table in the docstring)."""
    return {"dark": m[:, 0] / 255.0,
            "color_cast": np.hypot(m[:, 1] - usual_rg[0], m[:, 2] - usual_rg[1]),
            "noise": m[:, 3], "jpeg": m[:, 4], "low_res": np.exp(m[:, 5])}[problem]


LOW_IS_BAD = {"dark", "low_res"}
SCORE_NAME = {"dark": "brightness <", "color_cast": "colour distance >", "noise": "noise σ >",
              "jpeg": "blockiness >", "low_res": "sharpness <"}


def flagged(problem: str, score: np.ndarray, t: float) -> np.ndarray:
    return score < t if problem in LOW_IS_BAD else score > t


def thresholds_for(problem: str, clean: np.ndarray, bad: np.ndarray):
    """Round thresholds spread over the range where clean and degraded images lie."""
    if problem == "dark":
        return DARK_THRESHOLDS
    if problem == "color_cast":  # 93% of the images are grayscale (distance exactly 0): quantiles collapse
        return [0.01, 0.02, 0.04, 0.06, 0.08, 0.09, 0.093, 0.1]
    values = np.quantile(np.concatenate([clean, bad]), np.linspace(0.1, 0.9, 9))
    rounded = sorted({float("%.2g" % v) for v in values}, reverse=problem in LOW_IS_BAD)
    return rounded


def measure_all(sample: fc.Sample, transform: fc.Transform) -> np.ndarray:
    with ThreadPoolExecutor(8) as pool:
        return np.array(list(pool.map(lambda i: measure(transform(sample.images[i], i)), range(len(sample)))))


def choose_fixes():
    """problem -> (restoration, setting key, label, function), the best setting on the degraded set in step 3."""
    path = os.path.join(fc.RESULTS_DIR, "fer2025_step3_restoration.json")
    if not os.path.exists(path):
        raise SystemExit("Run first: python image_processing/fer2025_step3_restoration.py")
    step3 = json.load(open(path, encoding="utf-8"))
    fixes = {}
    for problem, candidates in CANDIDATE_FIXES.items():
        def best_acc(r):
            return step3[r]["settings"][step3[r]["best_for_degraded"]]["degraded"]["accuracy"]
        restoration = max(candidates, key=best_acc)
        key = step3[restoration]["best_for_degraded"]
        label, _, fn = setting(restoration, key)
        fixes[problem] = (restoration, key, label, fn)
    return fixes


def main():
    sample = fc.Sample()
    n = len(sample)
    fixes = choose_fixes()
    clean = fc.run(sample, "baseline")
    clean_m = measure_all(sample, fc.identity)
    usual_rg = np.median(clean_m[:, 1:3], axis=0)

    # ---------------- Part A: one threshold sweep per problem ----------------
    sections, data = [], {"fixes": {p: {"restoration": r, "setting": k, "label": lab}
                                    for p, (r, k, lab, _) in fixes.items()}}
    bad_m, bad_probs = {}, {}
    for problem in PROBLEMS:
        restoration, key, label, fn = fixes[problem]
        bad_probs[problem] = run_degraded(sample, problem)
        bad_m[problem] = measure_all(sample, degrade(problem))
        clean_fixed = run_restored(sample, "clean", key, fn)
        bad_fixed = run_restored(sample, problem, key, fn)
        s_clean, s_bad = score_of(problem, clean_m, usual_rg), score_of(problem, bad_m[problem], usual_rg)

        rows = [("None", np.zeros(n, bool), np.zeros(n, bool))]
        rows += [("%g" % t, flagged(problem, s_clean, t), flagged(problem, s_bad, t))
                 for t in thresholds_for(problem, s_clean, s_bad)]
        results = []
        for t, f_clean, f_bad in rows:
            sc = fc.score(sample, fc.mix(f_clean, clean_fixed, clean), clean)
            sb = fc.score(sample, fc.mix(f_bad, bad_fixed, bad_probs[problem]), bad_probs[problem])
            results.append({"threshold": t, "affected_clean": int(f_clean.sum()), "clean": sc,
                            "affected_degraded": int(f_bad.sum()), "degraded": sb})
        best = max(range(len(results)), key=lambda k: results[k]["clean"]["accuracy"]
                   + results[k]["degraded"]["accuracy"])
        dname = "%s %g" % (problem, DEFAULT[problem])
        lines = ["| %s threshold (%s t) | Affected (clean) | Accuracy (clean) | Affected (%s) | Accuracy (%s) |"
                 % (restoration, SCORE_NAME[problem], dname, dname), "|---|---|---|---|---|"]
        for k, r in enumerate(results):
            b = k == best
            lines.append("| %s | %s | %s | %s | %s |" % (
                "**%s**" % r["threshold"] if b else r["threshold"], fc.affected_cell(r["affected_clean"], n),
                fc.acc_cell(r["clean"]), fc.affected_cell(r["affected_degraded"], n), fc.acc_cell(r["degraded"])))
        sections.append(("%s → %s (%s)" % (problem, restoration, label), lines))
        data[problem] = {"restoration": restoration, "setting": key, "score": SCORE_NAME[problem],
                         "best_threshold": results[best]["threshold"], "rows": results}

    # ---------------- Part B: all detectors on a mixed set, percentile sweep ----------------
    rng = np.random.default_rng(0)
    condition = np.where(rng.random(n) < CLEAN_SHARE, "clean", rng.choice(PROBLEMS, n))
    mixed_m = clean_m.copy()
    mixed_probs = clean.copy()
    for problem in PROBLEMS:
        sel = condition == problem
        mixed_m[sel], mixed_probs[sel] = bad_m[problem][sel], bad_probs[problem][sel]

    def degrade_mixed(im, i):
        return degrade(condition[i])(im, i) if condition[i] != "clean" else im

    def restore(im, problems):
        for p in FIX_ORDER:
            if p in problems and not (p == "jpeg" and "noise" in problems):  # NLM is not run twice
                im = fixes[p][3](im)
        return im

    fix_tag = "_".join(fixes[p][1] for p in FIX_ORDER)
    oracle = fc.run(sample, "mixed%d+oracle_%s" % (100 * CLEAN_SHARE, fix_tag),
                    lambda im, i: restore(degrade_mixed(im, i), [condition[i]]),
                    subset=condition != "clean", fill=mixed_probs)
    lines = ["| percentile | Affected (clean) | Accuracy (clean) | Affected (mixed) | Accuracy (mixed) |",
             "|---|---|---|---|---|",
             "| None | 0 (0%%) | %s | 0 (0%%) | %s |" % (fc.acc_cell(fc.score(sample, clean)),
                                                       fc.acc_cell(fc.score(sample, mixed_probs)))]
    mixed_rows = []
    for p in PERCENTILES:
        quality = QualityFilter(clean_m, p)
        f_clean, f_mixed = quality.flags(clean_m), quality.flags(mixed_m)
        found = lambda flags, i: [PROBLEMS[k] for k in np.where(flags[i])[0]]  # noqa: E731
        pc = fc.run(sample, "clean+filter_p%g_%s" % (p, fix_tag), lambda im, i: restore(im, found(f_clean, i)),
                    subset=f_clean.any(1), fill=clean)
        pm = fc.run(sample, "mixed%d+filter_p%g_%s" % (100 * CLEAN_SHARE, p, fix_tag),
                    lambda im, i: restore(degrade_mixed(im, i), found(f_mixed, i)),
                    subset=f_mixed.any(1), fill=mixed_probs)
        mixed_rows.append({"percentile": p, "affected_clean": int(f_clean.any(1).sum()),
                           "clean": fc.score(sample, pc, clean), "affected_mixed": int(f_mixed.any(1).sum()),
                           "mixed": fc.score(sample, pm, mixed_probs),
                           "detected": {c: float(f_mixed[condition == c].any(1).mean()) for c in ["clean"] + PROBLEMS}})
    best = max(range(len(mixed_rows)), key=lambda k: mixed_rows[k]["clean"]["accuracy"]
               + mixed_rows[k]["mixed"]["accuracy"])
    for k, r in enumerate(mixed_rows):
        lines.append("| %s | %s | %s | %s | %s |" % (
            "**%g**" % r["percentile"] if k == best else "%g" % r["percentile"],
            fc.affected_cell(r["affected_clean"], n), fc.acc_cell(r["clean"]),
            fc.affected_cell(r["affected_mixed"], n), fc.acc_cell(r["mixed"])))
    s_oracle = fc.score(sample, oracle, mixed_probs)
    lines.append("| oracle (true problem known) | 0 (0%%) | %s | %s | %s |" % (
        fc.acc_cell(fc.score(sample, clean)), fc.affected_cell(int((condition != "clean").sum()), n),
        fc.acc_cell(s_oracle)))
    det = ["| percentile | " + " | ".join("flagged (%s)" % c for c in ["clean"] + PROBLEMS) + " |",
           "|---|" + "---|" * (len(PROBLEMS) + 1)]
    det += ["| %g | %s |" % (r["percentile"], " | ".join("%.0f%%" % (100 * r["detected"][c])
                                                        for c in ["clean"] + PROBLEMS)) for r in mixed_rows]
    sections += [("All detectors on a mixed set (50% clean, 10% per problem)", lines),
                 ("Mixed set: share of images flagged, by true condition", det)]
    data["mixed"] = {"rows": mixed_rows, "oracle": s_oracle,
                     "conditions": {c: int((condition == c).sum()) for c in ["clean"] + PROBLEMS}}

    # examples: one image per true condition, as degraded and after the filter at the best percentile
    quality = QualityFilter(clean_m, mixed_rows[best]["percentile"])
    f_mixed = quality.flags(mixed_m)
    examples = []
    for c in ["clean"] + PROBLEMS:
        i = int(np.where(condition == c)[0][0])
        im = degrade_mixed(sample.images[i], i)
        found_i = [PROBLEMS[k] for k in np.where(f_mixed[i])[0]]
        examples.append([(c, im), ("fixed: " + (",".join(found_i) or "none"), restore(im, found_i))])
    fc.save_examples(os.path.join(fc.RESULTS_DIR, "fer2025_step4_quality_filter_examples.png"), examples)

    fc.write_report(
        "fer2025_step4_quality_filter",
        "FER2025 step 4: quality filter, threshold sweep",
        ["%s images (%s). Fix of each problem = best setting on its degraded set in fer2025_step3: %s. "
         "Affected = images flagged and restored; the others are left untouched. `*` compares with the same "
         "images without any processing. Bold = best mean of the two accuracy columns."
         % ("{:,}".format(n), sample.tag,
            ", ".join("%s → %s (%s)" % (p, r, lab) for p, (r, k, lab, _) in fixes.items())),
         "Examples: fer2025_step4_quality_filter_examples.png"],
        sections, data)


if __name__ == "__main__":
    main()
