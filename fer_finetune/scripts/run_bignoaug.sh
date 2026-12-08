#!/usr/bin/env bash
# Step 1 on the big set: no augmentation, 195k leakage-safe photos, 2 seeds (same settings as `big`),
# then re-run the comparison so bignoaug sits beside big in outputs/big_results.md.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/fer/bin/python
for seed in 0 1; do
  [ -f outputs/runs/bignoaug_s${seed}/metrics.json ] && continue
  echo "=== bignoaug seed $seed $(date +%H:%M)"
  $PY scripts/train.py --pipeline base --train-split trainbig --no-aug --epochs 8 --name bignoaug --seed $seed 2>&1 \
    | grep -v Warn > outputs/logs/train_bignoaug_s${seed}.log
  tail -1 outputs/logs/train_bignoaug_s${seed}.log
done
$PY scripts/evaluate_big.py base noaug aug big bigclean bignoaug 2>&1 | grep -v Warn > outputs/logs/evaluate_bignoaug.log
echo BIGNOAUG_DONE $(date +%H:%M)
