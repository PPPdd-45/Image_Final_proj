#!/usr/bin/env bash
# base input, no augmentation at all, 2 seeds; then compare with base.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/fer/bin/python
for seed in 0 1; do
  [ -f outputs/runs/noaug_s${seed}/metrics.json ] && continue
  echo "=== noaug seed $seed $(date +%H:%M)"
  $PY scripts/train.py --pipeline base --no-aug --name noaug --seed $seed 2>&1 | grep -v Warn > outputs/logs/train_noaug_s${seed}.log
  tail -1 outputs/logs/train_noaug_s${seed}.log
done
$PY scripts/evaluate_aug.py base noaug aug 2>&1 | grep -v Warn > outputs/logs/evaluate_noaug.log
cp outputs/aug_results.md outputs/noaug_results.md
$PY scripts/evaluate_aug.py base aug aug_cond 2>&1 | grep -v Warn > /dev/null   # restore aug_results.md / fig_aug.png
echo NOAUG_DONE
