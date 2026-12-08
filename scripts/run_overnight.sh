#!/usr/bin/env bash
# Overnight: more data (196k) and model-based label cleaning. Base input, standard augmentation.
#   big       : all 196k trainbig images, 8 epochs
#   fold0/1   : 4-epoch models on one half, predicting the other half (for cleaning)
#   bigclean  : trainbig minus flagged label issues, 8 epochs
# Waits for the no-augmentation runs and the trainbig cache. Skips finished runs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/fer/bin/python
C=data/cache
until grep -q NOAUG_DONE outputs/logs/noaug.log 2>/dev/null; do sleep 60; done
until grep -q "cache done" outputs/logs/build_big.log 2>/dev/null; do sleep 60; done
$PY scripts/audit_leak.py data/splits_big.csv 2>&1 | grep -v Warn | tee outputs/logs/audit_leak.log

train() {  # name seed args...
  local name=$1 seed=$2; shift 2
  [ -f outputs/runs/${name}_s${seed}/metrics.json ] || [ -f outputs/runs/${name}_s${seed}/oof_probs.npy ] && return
  echo "=== $name seed $seed $(date +%H:%M)"
  $PY scripts/train.py --pipeline base --train-split trainbig --name $name --seed $seed "$@" 2>&1 | grep -v Warn > outputs/logs/train_${name}_s${seed}.log
  tail -1 outputs/logs/train_${name}_s${seed}.log
}

[ -f $C/trainbig_fold1.npy ] || $PY scripts/clean_labels.py folds
train big 0 --epochs 8
train fold0 0 --epochs 4 --subset $C/trainbig_fold1.npy --oof $C/trainbig_fold0.npy --skip-test
train fold1 0 --epochs 4 --subset $C/trainbig_fold0.npy --oof $C/trainbig_fold1.npy --skip-test
[ -f $C/trainbig_clean_idx.npy ] || $PY scripts/clean_labels.py flag 2>&1 | tee outputs/logs/clean_labels.log
train bigclean 0 --epochs 8 --subset $C/trainbig_clean_idx.npy
$PY scripts/evaluate_big.py base noaug aug big bigclean 2>&1 | grep -v Warn > outputs/logs/evaluate_big_interim.log
echo "INTERIM_EVAL $(date +%H:%M)"
train big 1 --epochs 8
train bigclean 1 --epochs 8 --subset $C/trainbig_clean_idx.npy
$PY scripts/evaluate_big.py base noaug aug big bigclean 2>&1 | grep -v Warn > outputs/logs/evaluate_big.log
echo "OVERNIGHT_DONE $(date +%H:%M)"
