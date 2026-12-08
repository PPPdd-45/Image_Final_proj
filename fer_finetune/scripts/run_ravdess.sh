#!/usr/bin/env bash
# RAVDESS ladder: fine-tune on train_filtered (actors 1-16), select on val (17-20), test on 21-24.
#   rav_noaug     HSEmotion start, train_filtered, no augmentation          (step 1)
#   rav_base      HSEmotion start, train_filtered, flip/crop augmentation   (step 2)
#   rav_all       HSEmotion start, all train frames, augmentation           (filtering comparison)
#   rav_fer       FER2025 195k model (big_s<seed>) start, train_filtered, aug  (step 4, "more data")
#   rav_fernoaug  FER2025 start, no augmentation                            (2x2 data x augmentation)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/fer/bin/python
SUB="--subset data/cache/rav_trainf_idx.npy"
train() {  # name seed args...
  local name=$1 seed=$2; shift 2
  [ -f outputs/runs/${name}_s${seed}/metrics.json ] && return
  echo "=== $name seed $seed $(date +%H:%M)"
  $PY scripts/train.py --pipeline base --train-split rav_train --val-split rav_val --test-split rav_test \
    --epochs 10 --name $name --seed $seed "$@" 2>&1 | grep -v Warn > outputs/logs/train_${name}_s${seed}.log
  tail -1 outputs/logs/train_${name}_s${seed}.log | cut -c1-200
}
for seed in 0 1; do
  train rav_noaug $seed $SUB --no-aug
  train rav_base $seed $SUB
  train rav_fer $seed $SUB --init outputs/runs/big_s${seed}/best.pt
  train rav_fernoaug $seed $SUB --no-aug --init outputs/runs/big_s${seed}/best.pt
  train rav_all $seed
done
echo RAVDESS_TRAIN_DONE $(date +%H:%M)
