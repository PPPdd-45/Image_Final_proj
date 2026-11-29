"""Step 0: baseline. Re-run the chosen model on the stored RAVDESS crops with no image processing.

Why: every later step is compared against this number, so first check that the evaluation code in common.py
reproduces the result in results/ravdess/report.md (enet_b0_8_va_mtl: clip macro-F1 61.4%, frame macro-F1 52.1%).
It also runs a sanity check of the paired bootstrap (baseline vs itself must give a difference of exactly 0).

Before:  python evaluation/extract_ravdess.py datasets/RAVDESS results/ravdess      (once, ~7 min)
Run:     python image_processing/step0_baseline.py                                 (all frames)
         python image_processing/step0_baseline.py --every 3                       (5 fps subset used by steps 2-4)
Output:  image_processing/results/step0_baseline.md / .json
"""
import argparse

import common

EXPECTED_CLIP_F1 = 0.614  # results/ravdess/report.md, all frames
EXPECTED_FRAME_F1 = 0.521
FULL_RAVDESS_CLIPS = 1248  # 24 actors x 52 clips (calm removed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=common.DEFAULT_DATA_DIR, help="folder written by extract_ravdess.py")
    parser.add_argument("--every", type=int, default=1, help="use every n-th frame (1 = all frames)")
    args = parser.parse_args()

    frames = common.load_ravdess(args.data, args.every)
    model = common.load_model()
    probs = {"baseline": common.predict_condition(frames, model, "baseline")}

    rows, data = common.comparison_report(frames, probs, [
        common.Comparison("baseline", note="no image processing"),
        common.Comparison("baseline", reference="baseline", note="sanity check: must be +0.0 [+0.0, +0.0]"),
    ])
    summary = data["baseline"]["summary"]
    check = []
    if summary["n_clips"] < FULL_RAVDESS_CLIPS:
        check = ["Subset of RAVDESS (%d of %d clips): not comparable with the 61.4%% in results/ravdess/report.md, "
                 "which uses all 24 actors." % (summary["n_clips"], FULL_RAVDESS_CLIPS)]
    elif args.every == 1:
        ok = (abs(summary["clip_macro_f1"] - EXPECTED_CLIP_F1) < 0.005
              and abs(summary["frame_macro_f1"] - EXPECTED_FRAME_F1) < 0.005)
        check = ["Reproduces results/ravdess/report.md (clip 61.4%%, frame 52.1%%): **%s**" % ("yes" if ok else "NO")]
        if not ok:
            check.append("Check that results/ravdess/ came from the same extract_ravdess.py and model files.")

    common.write_report(
        "step0_baseline_" + frames.tag,
        "Step 0: baseline (no image processing)",
        ["%d clips, %d frames (%s)." % (summary["n_clips"], summary["n_frames"], frames.tag)] + check,
        [("Result", rows), ("Clip recall per class", common.recall_table(frames, probs, ["baseline"]))],
        data)


if __name__ == "__main__":
    main()
