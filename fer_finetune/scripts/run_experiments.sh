#!/usr/bin/env bash
# Full preprocessing experiment. Assumes data/splits.csv and data/cache/ (scripts/precompute.py).
# Logs to outputs/logs/. Each training run is skipped if its metrics.json already exists.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/fer/bin/python
mkdir -p outputs/logs
PIPES="base gray gray_clahe gray_sharp gray_align full"

# 1. robustness caches on CPU in the background (1000 test images/class, 3 degradations)
(
  $PY - <<'PYEOF'
import pandas as pd
s = pd.read_csv("data/splits.csv", dtype={"key": str})
t = s[s.split == "test"].groupby("label").head(1000).assign(split="testsub")
t.to_csv("data/splits_testsub.csv", index=False)
PYEOF
  $PY scripts/precompute.py --splits data/splits_testsub.csv --only testsub
  for d in dark blur noisy_jpeg; do
    $PY scripts/precompute.py --splits data/splits_testsub.csv --only testsub --degrade $d
  done
) > outputs/logs/precompute_robustness.log 2>&1 &
ROB=$!

# 2. zero-shot (pretrained model, 224 px)
[ -f outputs/zeroshot.csv ] || $PY scripts/evaluate.py zeroshot 2>&1 | grep -v Warn | tee outputs/logs/zeroshot.log

# 3. fine-tuning: 6 pipelines x 2 seeds, identical recipe
for seed in 0 1; do
  for p in $PIPES; do
    [ -f outputs/runs/${p}_s${seed}/metrics.json ] && continue
    echo "=== $p seed $seed $(date +%H:%M)"
    $PY scripts/train.py --pipeline $p --seed $seed 2>&1 | grep -v Warn > outputs/logs/train_${p}_s${seed}.log
    tail -1 outputs/logs/train_${p}_s${seed}.log
  done
done

# 4. robustness evaluation
wait $ROB
$PY scripts/evaluate.py robustness 2>&1 | grep -v Warn | tee outputs/logs/robustness.log
echo ALL_DONE
