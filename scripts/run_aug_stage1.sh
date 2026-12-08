#!/usr/bin/env bash
# Stage 1: base input + random classical-filter augmentation, 2 seeds.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/fer/bin/python
# contrast scores for every cached split (used by conditional CLAHE)
$PY - <<'PYEOF'
import glob, os, sys, numpy as np
sys.path.insert(0, "src")
from fer.photo import contrast
for f in glob.glob("data/cache/*_base.npy"):
    out = f.replace("_base.npy", "_contrast.npy")
    if not os.path.exists(out):
        np.save(out, contrast(np.load(f, mmap_mode="r")))
PYEOF
for seed in 0 1; do
  [ -f outputs/runs/aug_s${seed}/metrics.json ] && continue
  echo "=== aug seed $seed $(date +%H:%M)"
  $PY scripts/train.py --pipeline base --aug --name aug --seed $seed 2>&1 | grep -v Warn > outputs/logs/train_aug_s${seed}.log
  tail -1 outputs/logs/train_aug_s${seed}.log
done
echo STAGE1_DONE
