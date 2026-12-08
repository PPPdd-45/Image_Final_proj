# Fine-tuning HSEmotion `enet_b0_8_va_mtl` on FER2025

## Layout
```
fer_finetune/
  environment.txt          pinned package list (pip freeze of the `fer` env; +opencv-contrib-python-headless 4.10, tabulate)
  models/enet_b0_8_va_mtl.pt   pretrained HSEmotion model (full pickled timm model, 16.4 MB)
  data/raw/*.tar           FER2025, 7 tars, 9.46 GB, kept packed (SHA-256 checked)
  data/index.csv           one row per image: tar, byte offset, size, label, real format, size, mode, sha1
  src/fer/constants.py     class lists, FER2025 -> HSE head index map, normalisation
  src/fer/model.py         load_hsemotion(), make_7class_head(), best_device()
  src/fer/data.py          TarImageDataset (reads straight from the tars), train/eval transforms
  scripts/download_dataset.sh   re-download + verify the dataset (pinned to HF commit d187cd3)
  scripts/build_index.py   builds data/index.csv in one pass over the tars
  scripts/smoke_test.py    checks model, head, device and zero-shot accuracy on a sample
  src/fer/preprocess.py    classical pipelines: gray, align (YuNet), denoise, CLAHE, sharpen
  scripts/group_duplicates.py, make_splits.py   duplicate groups -> leakage-safe splits
  scripts/precompute.py, train.py, evaluate.py, gradcam.py, analyze_preprocessing.py, summarize.py
  scripts/run_experiments.sh   the preprocessing experiment (see REPORT.md)
  REPORT.md                results of the preprocessing experiment
  third_party/face-emotion-recognition   HSEmotion repo (code only, model binaries excluded)
  outputs/                 logs, checkpoints, figures
```

## Machine notes
- `data` is a symlink to `~/fer_finetune_data`, outside iCloud. ~/Documents is synced by iCloud,
  which offloaded the tars even inside a `.nosync` folder (`ls -lO` shows `dataless`; reads return
  nothing). If that happens, re-run scripts/download_dataset.sh for the affected tar.
- torch 2.3 on MPS: `grid_sample` copies channel 0 into all channels (train.py works around it),
  antialiased `interpolate` is missing, and EfficientNet training is slow at 224 px (74 img/s).
- `models/face_detection_yunet_2023mar.onnx` (OpenCV Zoo) is used for alignment.

## Environment
```
conda activate fer          # Python 3.9, torch 2.3.0, torchvision 0.18.0, timm 0.9.7, numpy<2
python scripts/smoke_test.py
```
On this Mac, torch uses the Apple GPU through `mps`; `best_device()` picks
cuda > mps > cpu, so the same code runs unchanged on a CUDA machine. There, install
the CUDA build: `pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121`.

## Labels
FER2025 `.cls` is 0-6 = Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.
The model's logits 0-7 are Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness,
Surprise; 8 = valence, 9 = arousal. `FER_TO_HSE = [0, 2, 3, 4, 5, 6, 7]`.
`make_7class_head()` swaps in Linear(1280, 7) initialised from those 7 pretrained rows.

## Data notes
- Every tar member is named `*.jpg` whatever its content; most are really PNG. Decode with
  PIL by content (TarImageDataset does), never by extension.
- Mixed grayscale/RGB: always `.convert("RGB")`.
- FER2025 is built from FER2013, AffectNet, CK+ and RAF-DB. The pretrained model was trained
  on AffectNet, so some test images may be ones it has already seen.
- Heavy duplication (~548k distinct pictures): split train/val/test by duplicate group.
  `index.csv` has `sha1` for exact duplicates; flips, re-crops and adjacent video frames need
  a perceptual-hash or embedding grouping step. Not done yet.

## License
FER2025 is CC BY-NC 4.0 (non-commercial, attribution); its source datasets carry their own
research-only terms. HSEmotion code/models: see third_party/face-emotion-recognition/LICENSE.
