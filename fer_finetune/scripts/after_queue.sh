#!/usr/bin/env bash
# Runs after run_experiments.sh: re-train base seed 0 (first attempt hit the MPS grid_sample
# channel bug), then the post-training analyses.
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/fer/bin/python
until grep -q ALL_DONE outputs/logs_run_experiments.txt; do sleep 30; done
[ -f outputs/runs/base_s0/metrics.json ] || $PY scripts/train.py --pipeline base --seed 0 2>&1 | grep -v Warn > outputs/logs/train_base_s0.log
tail -1 outputs/logs/train_base_s0.log
$PY scripts/evaluate.py robustness 2>&1 | grep -v Warn > outputs/logs/robustness.log
$PY scripts/gradcam.py --seed 0 2>&1 | grep -v Warn > outputs/logs/gradcam.log
$PY scripts/summarize.py > outputs/logs/summarize.log 2>&1
echo AFTER_DONE
