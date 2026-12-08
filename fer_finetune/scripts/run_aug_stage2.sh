#!/usr/bin/env bash
# Stage 2: calibrate the conditional-CLAHE threshold on validation with the aug models,
# train aug + conditional CLAHE (2 seeds), evaluate everything.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/fer/bin/python
until grep -q STAGE1_DONE outputs/logs/stage1.log; do sleep 30; done
$PY scripts/calibrate_threshold.py aug_s0 aug_s1 2>&1 | grep -v Warn > outputs/logs/calibrate.log
THR=$($PY -c "import json; print(round(json.load(open('outputs/threshold.json'))['crossover'], 3))")
echo "crossover threshold $THR"
for seed in 0 1; do
  [ -f outputs/runs/aug_cond_s${seed}/metrics.json ] && continue
  echo "=== aug_cond seed $seed $(date +%H:%M)"
  $PY scripts/train.py --pipeline base --aug --cond-thr $THR --name aug_cond --seed $seed 2>&1 | grep -v Warn > outputs/logs/train_aug_cond_s${seed}.log
  tail -1 outputs/logs/train_aug_cond_s${seed}.log
done
$PY scripts/evaluate_aug.py base aug aug_cond 2>&1 | grep -v Warn > outputs/logs/evaluate_aug.log
echo STAGE2_DONE
