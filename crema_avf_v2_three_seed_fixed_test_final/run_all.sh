#!/usr/bin/env bash
set -euo pipefail

ROOT="/data_sata/Asad/Papers Work/AV_Emotion_Paper1"
PY="/home/Asad/miniconda3/envs/phd_research/bin/python"
JOB="$ROOT/crema_avf_v2_three_seed_fixed_test_final"

cd "$ROOT"

echo "STARTED: $(date --iso-8601=seconds)"

for SEED in 1 2; do
    echo "=== FIXED TEST INFERENCE: SEED $SEED ==="
    "$PY" -u "$JOB/seed${SEED}/evaluate.py"
    test -f "$JOB/seed${SEED}/avf_test_predictions.npz"
    test -f "$JOB/seed${SEED}/summary.json"
    echo "SEED $SEED FIXED TEST COMPLETE"
done

echo "=== BUILDING FINAL LOCKED ENSEMBLE ==="
"$PY" -u "$JOB/finalize.py"

echo "ALL FINAL TEST WORK COMPLETE: $(date --iso-8601=seconds)"
