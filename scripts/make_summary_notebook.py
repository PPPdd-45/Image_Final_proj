"""Generate notebooks/final_summary.ipynb (FER2025 final models + CLAHE experiment)."""
import sys

import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Facial expression recognition on FER2025: final models and CLAHE experiment

Fine-tuning the pretrained **HSEmotion `enet_b0_8_va_mtl`** model (EfficientNet-B0) to recognise 7 emotions
(Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) on **FER2025**, adding one technique at a time and
measuring what each one changes.

**Headline results (FER2025 test set, 17,500 photos)**

* Final model: **71.3 % accuracy, macro F1 71.3 %**, up from 54.8 % for plain fine-tuning and 45.5 % with no fine-tuning.
* The largest gains come from more training data (+11.9 points) and augmentation (+2.7 points).
* CLAHE does not raise overall accuracy. Applied only to low-contrast photos it helps dark photos (+1.3 to +1.5 points),
  but real FER2025 test photos are rarely low-contrast.

This notebook reads saved result files from `outputs/`; it does not need the dataset or the trained models.
The scripts that produced every number are in `scripts/` (see the table at the end).
""")

code(r"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT = ROOT / "outputs"
pd.set_option("display.precision", 1)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
""")

md(r"""
## 1. Setup

| Item | Value |
|---|---|
| Dataset | FER2025: 7 emotions; built from FER2013, AffectNet, CK+ and RAF-DB (CC BY-NC 4.0) |
| Test set | 17,500 photos (2,500 per emotion) |
| "No copy" test subset | 14,621 test photos with no copy (rotated, re-cropped or watermarked) in any training set |
| Training sets | 35,000 photos (steps 1-3) and 195,008 photos (steps 1b, 4-6) |
| Duplicate removal | Perceptual hash (pHash, also mirrored, and rotated every 3° within ±45°): any training photo that is a copy of a validation or test photo is removed |
| Model | HSEmotion `enet_b0_8_va_mtl`: EfficientNet-B0, pretrained on VGGFace2 (faces) then AffectNet (emotions); 8-emotion head reduced to our 7 |
| Input | 112 × 112 colour, ImageNet normalisation |
| Training | AdamW, lr 3e-4 (head 9e-4), weight decay 0.05, batch 64, label smoothing 0.1, cosine schedule with warm-up; best round chosen on validation macro F1 |
| Rounds (epochs) | 6 on 35k photos, 8 on 195k photos |
| Hardware | MacBook Air M4, 16 GB, PyTorch 2.3 on the Apple GPU (MPS) |

**Why HSEmotion:** built for facial emotion recognition (faces first, then expressions), small and fast
(4.0 M parameters, about 9 ms per photo), its emotions include all 7 of ours, and it is public with published papers.
Caveat: AffectNet is one of FER2025's sources, so the pretrained model may have seen some FER2025 photos before.

### Augmentation used in the final models
Applied at random to every training photo every time it is used; never to test photos.

| # | Augmentation | Setting |
|---|---|---|
| 1 | Horizontal flip | 50 % chance |
| 2 | Rotation | random, −10° to +10° |
| 3 | Scale (zoom) | random, 0.9× to 1.1× |
| 4 | Shift | random, up to ±6 % of the image, horizontally and vertically |
| 5 | Brightness | random, −0.2 to +0.2 (on the 0-1 pixel scale) |
| 6 | Contrast | random, 0.8× to 1.2×, around the photo's average brightness |

Steps 1-4 are one geometric transform; empty edges are filled by mirroring the border pixels.
The filter augmentations (CLAHE, sharpening, grayscale) were tested in section 3 and **not** used.
""")

md(r"""
## 2. Final models: the improvement ladder

Each step adds one technique. Single-model rows average two training runs (seeds 0 and 1), except 1b (one run).

* **Mirrored-photo averaging** (test-time augmentation): predict on the photo and its mirror image, average the probabilities.
* **2-model averaging** (seed ensemble): two models trained with different random seeds, average their (mirrored) predictions.
* **Label cleaning**: two helper models flag training photos whose label they disagree with (15.8 %), which are removed.

Precision, recall and F1 are macro-averaged. On the full test set recall equals accuracy because every emotion has 2,500 photos.
Times: per photo on the M4, "one by one" = one photo at a time (live use), "batch 256" = labelling a folder.
""")

code(r"""
lad = pd.read_csv(OUT / "ladder_metrics.csv", dtype={"step": str})
b1 = pd.read_csv(OUT / "ladder_bignoaug_metrics.csv", dtype={"step": str})
tim = pd.read_csv(OUT / "ladder_timing.csv", dtype={"step": str})[["step", "ms_per_photo_batch1", "ms_per_photo_batch256"]]
tim = pd.concat([tim, tim[tim.step == "1"].assign(step="1b")])  # same architecture and passes as step 1
order = ["0", "1", "2", "3", "1b", "4", "5", "6"]
ladder = (pd.concat([lad, b1]).merge(tim, on="step").set_index("step").loc[order].reset_index())
ladder = ladder.rename(columns={"accuracy_strict": "accuracy (no copy)", "ms_per_photo_batch1": "ms/photo one by one",
                                "ms_per_photo_batch256": "ms/photo batch 256"})
ladder["technique"] = ladder.technique.replace({
    "Step 1 + more data (195k), no augmentation (seed 0)": "Step 1 + more data (195k), no augmentation*",
    "+ more data, copies removed (195k)": "Step 3 + more data, copies removed (195k)"})
cols = ["step", "technique", "accuracy", "precision", "recall", "f1", "accuracy (no copy)",
        "ms/photo one by one", "ms/photo batch 256"]
ladder[cols].style.format(precision=1, subset=cols[2:]).format(precision=2, subset=cols[-1:]).hide(axis="index")
""")

md(r"""
\* Step 1b is one training run (seed 0); it shows the effect of more data without augmentation.
""")

code(r"""
main = ladder[ladder.step != "1b"].reset_index(drop=True)
labels = [f"{s}  {t}" for s, t in zip(main.step, main.technique)]
fig, ax = plt.subplots(figsize=(8, 3.6))
y = range(len(main))[::-1]
ax.barh(list(y), main.accuracy, color=[GRAY if s == "5" else BLUE for s in main.step], height=0.6)
for yi, v in zip(y, main.accuracy):
    ax.text(v + 0.4, yi, f"{v:.1f}", va="center", fontsize=8)
ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=8)
ax.set_xlim(40, 75); ax.set_xlabel("accuracy on FER2025 test (%)")
ax.set_title("Improvement ladder (step 5, grey, was dropped)", fontsize=10, loc="left")
ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
""")

md(r"""
### Gain from each step

| Step | Technique | Gain (points) |
|---|---|---|
| 0 → 1 | Fine-tuning | +9.3 |
| 1 → 2 | Augmentation | **+2.7** (95 % CI +2.2 to +3.2) |
| 2 → 3 | Mirrored-photo averaging | +0.7 (95 % CI +0.4 to +1.0) |
| 3 → 4 | More data, copies removed | **+11.9** |
| 4 → 5 | Label cleaning | −2.0 (dropped) |
| 4 → 6 | 2-model averaging | +1.2 |

Confidence intervals: paired bootstrap over test photos. All gains hold on the "no copy" subset.
Label cleaning hurt: most flagged photos were hard but correctly labelled examples.
""")

md(r"""
### More data × augmentation

Same recipe in every cell; one training run each (seed 0), single model, no mirroring.
""")

code(r"""
da = pd.read_csv(OUT / "data_aug_eval.csv")
t = da[da.variant == "single"].pivot(index="augmentation", columns="data", values="acc").loc[["no aug", "aug"], ["35k", "195k"]]
t.loc["gain from augmentation"] = t.loc["aug"] - t.loc["no aug"]
t["gain from more data"] = t["195k"] - t["35k"]
t.round(1)
""")

md(r"""
More data adds about 12 points with or without augmentation; augmentation adds about 3 points at either data size
(slightly less with more data). The two techniques add up.

### Resources of the final model (step 6)

| Resource | Value |
|---|---|
| Models | 2 × EfficientNet-B0 |
| Parameters | 4.0 M per model (8.0 M total) |
| Model files | 16.3 MB per model (32.7 MB total) |
| Compute per look | ≈ 0.1 GMACs (estimated from EfficientNet-B0's 0.39 GMACs at 224 px, scaled to 112 px) |
| Looks per photo | 4 (2 models × original and mirrored) |
| Training data | 195,008 photos (7.3 GB cache at 112 px) |
| Training time | ≈ 2.4 h per model, 8 rounds (≈ 4.8 h total) |
| Inference, one by one | 33.3 ms per photo (≈ 30 photos/s) |
| Inference, batch 256 | 2.9 ms per photo (≈ 340 photos/s) |
| GPU memory | ≈ 83 MB one by one; ≈ 2.1 GB at batch 256 |
| Process memory (RAM) | ≈ 0.6 GB |

A single model with one look (step 4 without averaging, 69.2 %) needs a quarter of the time: about 9 ms per photo.
""")

md(r"""
## 3. CLAHE experiment

**CLAHE** (Contrast-Limited Adaptive Histogram Equalisation) evens out brightness locally, which can make faces in dark or
flat photos clearer. Question: does it improve emotion recognition, and on which photos?

### Settings
| Setting | Value |
|---|---|
| Implementation | OpenCV `createCLAHE` |
| Clip limit | 2.0 (as augmentation: random 1.0 to 3.0) |
| Tile grid | 4 × 4 (28 × 28-pixel tiles on a 112 × 112 photo) |
| Applied to | brightness only (L channel of LAB), so colours are kept |

### Contrast score and thresholds
Each photo gets a **contrast score = (98th percentile − 2nd percentile of brightness) / 255**, from 0 (flat) to 1 (full range).
Conditional CLAHE is applied only to photos whose score is **below a threshold**.

* **Tukey threshold** (no labels): the standard outlier fence on the training photos' scores, **Q1 − 1.5 × IQR**.
* **Crossover threshold** (uses validation labels): the contrast score where CLAHE switches from helping to hurting.
  Validation photos plus darkened copies are grouped by score (steps of 0.05); in each group, gain = accuracy with CLAHE −
  accuracy without (smoothed over 3 neighbouring groups). The crossover is the highest score at which the gain is still positive.
""")

code(r"""
import inspect, sys
sys.path.insert(0, str(ROOT / "src"))
try:
    from fer import photo
    print(inspect.getsource(photo.contrast)); print(inspect.getsource(photo.clahe))
except ImportError as e:  # needs opencv; the source is in src/fer/photo.py
    print("could not import fer.photo:", e)
""")

code(r"""
th = json.load(open(OUT / "threshold.json"))
q1, q3 = 0.6392, 0.8706  # quartiles of the 35,000 training photos' contrast scores (scripts/calibrate_threshold.py)
print(f"Tukey     = Q1 - 1.5 x IQR = {q1:.4f} - 1.5 x {q3 - q1:.4f} = {th['tukey']:.3f}"
      f"  ({th['frac_train_below']['tukey']:.1%} of training photos below)")
print(f"Crossover = {th['crossover']:.2f}  ({th['frac_train_below']['crossover']:.1%} of training photos below)")
""")

md(r"""
### Finding the crossover: CLAHE gain by contrast score (validation + darkened validation)
""")

code(r"""
bins = pd.read_csv(OUT / "threshold_bins.csv")
fig, ax = plt.subplots(figsize=(7.5, 3.2))
x = (bins.lo + bins.hi) / 2
ax.bar(x, bins.gain * 100, width=0.045, color="#c8c8c8",
       label="gain per group")
ax.plot(x, bins.gain_smooth * 100, color=BLUE, lw=2, marker="o", ms=4, label="smoothed gain")
ax.axhline(0, color=GRAY, lw=0.8)
ax.axvline(th["crossover"], color="#191919", ls=":", lw=1.2)
ax.text(th["crossover"] + 0.01, ax.get_ylim()[1] * 0.85, f"crossover {th['crossover']:.2f}", fontsize=8)
ax.set_xlabel("contrast score"); ax.set_ylabel("accuracy gain from CLAHE (points)")
ax.legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()
bins.assign(gain=bins.gain * 100, gain_smooth=bins.gain_smooth * 100)[["lo", "hi", "n", "gain", "gain_smooth"]] \
    .rename(columns={"n": "photos", "gain": "gain (points)", "gain_smooth": "smoothed gain (points)"}) \
    .style.hide(axis="index").format({"lo": "{:.2f}", "hi": "{:.2f}", "gain (points)": "{:+.1f}", "smoothed gain (points)": "{:+.2f}"})
""")

md(r"""
The lower the contrast, the more CLAHE helps (about +5 to +8 points on very flat photos). Between about 0.35 and 0.45
the gain is close to zero, and above 0.45 CLAHE hurts.

### Validation sweep: accuracy for each threshold
CLAHE applied at prediction time to the already-trained models (no retraining per threshold); 4,900 validation photos
and a darkened copy of them.
""")

code(r"""
sw = pd.read_csv(OUT / "threshold_sweep.csv")
v = sw[sw.thr.isin([0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8])].copy()
n_val = 4900
pd.DataFrame({"CLAHE threshold": v.thr.map(lambda t: "none" if t == 0 else f"{t:g}"),
              "affected (clean)": (v.frac_clean * n_val).round().astype(int),
              "accuracy clean (%)": v.acc_clean * 100,
              "affected (dark)": (v.frac_dark * n_val).round().astype(int),
              "accuracy dark (%)": v.acc_dark * 100}).style.hide(axis="index").format({"accuracy clean (%)": "{:.2f}", "accuracy dark (%)": "{:.2f}"})
""")

md(r"""
### Test sweep: overall accuracy on the real FER2025 test set
Base model (two runs averaged), CLAHE applied only to photos below the threshold.
""")

code(r"""
ts = pd.read_csv(OUT / "clahe_threshold_test_sweep.csv")
ts["CLAHE threshold"] = ts.threshold.map(lambda t: "none" if t == 0 else ("all photos" if t > 1 else f"{t:g}"))
display(ts[["CLAHE threshold", "affected", "pct", "acc"]].rename(
    columns={"affected": "photos affected", "pct": "% affected", "acc": "accuracy (%)"}).style.hide(axis="index")
    .format({"% affected": "{:.1f}", "accuracy (%)": "{:.2f}"}))
fig, ax = plt.subplots(figsize=(6.5, 3))
p = ts[ts.threshold <= 1]
ax.plot(p.threshold, p.acc, color=BLUE, lw=2, marker="o", ms=4)
ax.axvline(th["crossover"], color="#191919", ls=":", lw=1.2)
ax.set_xlabel("CLAHE threshold (contrast score)"); ax.set_ylabel("test accuracy (%)")
ax.set_title("Real FER2025 test set: no threshold improves overall accuracy", fontsize=10, loc="left")
plt.tight_layout(); plt.show()
""")

md(r"""
### All CLAHE methods on the FER2025 test set (35k training set, two runs averaged)
""")

code(r"""
ae = pd.read_csv(OUT / "aug_eval.csv")
ae = ae[ae.set == "test"].set_index(["run", "test_cond"])
res = pd.read_csv(OUT / "results.csv").set_index("pipeline")
rows = [
    ("No CLAHE (base)", "-", ae.loc[("base", "none"), "acc"]),
    ("CLAHE on every photo (after grayscale), train and test", "all photos", res.loc["gray_clahe", "test_acc"]),
    ("CLAHE as random augmentation (25 % of training photos, clip 1-3)", "random", ae.loc[("aug", "none"), "acc"]),
    ("Conditional CLAHE at test time", f"Tukey {th['tukey']:.2f}", ae.loc[("base", "tukey"), "acc"]),
    ("Conditional CLAHE at test time", f"Crossover {th['crossover']:.2f}", ae.loc[("base", "crossover"), "acc"]),
    ("Augmentation + conditional CLAHE at test time", f"Crossover {th['crossover']:.2f}", ae.loc[("aug", "crossover"), "acc"]),
    ("Augmentation + conditional CLAHE in train and test", f"Crossover {th['crossover']:.2f}",
     ae.loc[("aug_cond", "crossover"), "acc"]),
]
pd.DataFrame(rows, columns=["Method", "Threshold", "Accuracy (%)"]).assign(**{"Accuracy (%)": lambda d: d["Accuracy (%)"] * 100}) \
    .style.hide(axis="index").format({"Accuracy (%)": "{:.2f}"})
""")

md(r"""
### On dark photos
On a darkened copy of 7,000 test photos (gamma 2.2, brightness × 0.55 + 10), conditional CLAHE raised accuracy from
52.6 % to 53.9 % (Tukey, +1.3) and 54.1 % (crossover, +1.5), without changing clean photos.
""")

md(r"""
## 4. Inside the final model: last convolutional layer heatmaps

Which features does the model use? We look at the **last convolutional layer** (`conv_head` + BN + SiLU) of one final model
(`big_s0`, 112 px input). It has 1,280 filters, each giving a **4×4 map** over the face, and it feeds the classifier
directly:

$$\text{score}_c = b_c + \sum_k W_{c,k}\cdot \operatorname{mean}(A_k)$$

So $W_{c,k}\cdot\operatorname{mean}(A_k)$ is filter $k$'s exact contribution to emotion $c$. For each emotion we pick the
3 filters whose contribution is largest on correctly classified photos of that emotion **minus** their contribution on all
other photos (strong *and* specific). The 4×4 maps are upscaled (bicubic) to the face size, which is why they look smooth;
each filter row uses one colour scale.
""")

code(r"""
from IPython.display import Image, display
display(Image(filename=str(OUT / "fig_happy_filters.png"), width=900))
display(Image(filename=str(OUT / "fig_happy_filter_selectivity.png"), width=900))
pd.read_csv(OUT / "happy_filters.csv")[["channel", "weight_to_happy", "contribution_happy", "contribution_other",
                                        "peak_in_lower_half_%"]].round(3)
""")

md(r"""
**Happy: the model looks at the smile.** All three Happy filters (421, 742, 773) fire on the mouth and lower face: their
strongest cell is in the lower half of the face on 95-98 % of Happy test photos. They stay near zero on Sad and Neutral
faces, and their mean activation is negative for every other emotion, so they are specific to Happy, not just "a mouth".
""")

code(r"""
display(Image(filename=str(OUT / "fig_sad_filters_vs_fear.png"), width=900))
display(Image(filename=str(OUT / "fig_sad_filter_selectivity.png"), width=900))
pd.read_csv(OUT / "sad_filters.csv")[["channel", "weight_to_target", "contribution_target", "contribution_other",
                                      "peak_in_lower_half_%", "mean_act_Fear", "mean_act_Sad"]].round(3)
""")

md(r"""
**Sad: mouth and eyes, and the link to Fear.** Filter 562 fires on the mouth and chin (peak in the lower half on 94 % of
Sad photos) and filter 538 on the eyes and brows. Filter 562 is almost as active on Fear (mean 0.17) as on Sad (0.19):
a tense, pulled-down mouth looks the same in both. In the last column, a Fear face that the model calls Sad lights up
filter 562 on the mouth and 538 on the eyes, while a wide-open "scream" Fear face does not. This matches the confusion
matrix, where 9.6 % of Fear photos are predicted as Sad.

*Faces shown are FER2025 test photos (CC BY-NC 4.0), used for non-commercial teaching.*
""")

md(r"""
## 5. Conclusions

1. **Final model: 71.3 % accuracy and macro F1 on FER2025** (70.8 % on test photos with no copy in training),
   from 54.8 % with plain fine-tuning.
2. **More data (+11.9) and augmentation (+2.7) are the main gains**; they add up. Mirrored-photo averaging (+0.7) and
   2-model averaging (+1.2) add a little more at 2× and 4× the inference time.
3. **Duplicate removal with perceptual hashing is essential**: without it, rotated and re-cropped copies of test photos
   in the training data inflated accuracy to 73.7 %.
4. **Label cleaning hurt (−2.0)**: the flagged photos were mostly hard but correct examples.
5. **CLAHE does not improve overall accuracy.** On every photo it hurts (−1.4). Applied only to low-contrast photos it helps
   dark photos (+1.3 to +1.5) without hurting clean ones, but only 0.8 % (Tukey) to 6.2 % (crossover) of real FER2025
   test photos are low-contrast. It is a targeted fix for poor lighting, not a general improvement.
6. **The model uses meaningful face regions**: the last-layer filters that drive Happy fire on the smile, and the Sad
   filters fire on the mouth and eyes; one mouth filter is shared with Fear, which explains the Fear → Sad confusion.

## References
* Savchenko, A. V. (2021). Facial expression and attributes recognition based on multi-task learning of lightweight
  neural networks. IEEE SISY 2021. arXiv:2103.17107
* Savchenko, A. V., Savchenko, L. V., & Makarov, I. (2022). Classifying emotions and engagement in online learning based on
  a single facial expression recognition neural network. IEEE Transactions on Affective Computing.
* Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep
  ensembles. NeurIPS 2017. arXiv:1612.01474
* Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks.
  NeurIPS 2012.
* Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. Graphics Gems IV, 474-485.
* Tukey, J. W. (1977). Exploratory Data Analysis. Addison-Wesley.

## Where the numbers come from
| Result | Script | File |
|---|---|---|
| Ladder: precision / recall / F1 | `scripts/ladder_metrics.py` | `outputs/ladder_metrics.csv` |
| Step 1b | `scripts/compare_data_aug.py` | `outputs/ladder_bignoaug_metrics.csv`, `outputs/data_aug_eval.csv` |
| Inference time | `scripts/ladder_timing.py` | `outputs/ladder_timing.csv` |
| Thresholds, crossover, validation sweep | `scripts/calibrate_threshold.py` | `outputs/threshold.json`, `threshold_bins.csv`, `threshold_sweep.csv` |
| CLAHE methods on test | `scripts/evaluate_aug.py`, `scripts/summarize.py` | `outputs/aug_eval.csv`, `outputs/results.csv` |
| Test threshold sweep | `scripts/clahe_test_sweep.py` | `outputs/clahe_threshold_test_sweep.csv` |
| Last-layer heatmaps | `scripts/class_filters.py Happy`, `scripts/class_filters.py Sad Fear` | `outputs/fig_happy_filters.png`, `fig_sad_filters_vs_fear.png`, `happy_filters.csv`, `sad_filters.csv` |
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, out)
print("wrote", out)
