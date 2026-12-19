#!/usr/bin/env bash
set -euo pipefail

ROOT="/data_sata/Asad/Papers Work/AV_Emotion_Paper1"
SEED="$1"
GPU_UUID="$2"
PY="$ROOT/tools/avfmae_compat_env/bin/python"
LOG="$ROOT/crema_avf_seed${SEED}_validation.log"

cd "$ROOT"
export AVF_ASSIGNED_GPU_UUID="$GPU_UUID"

echo "=== SEED $SEED START | GPU $GPU_UUID ===" | tee -a "$LOG"

for FOLD in 0 1 2 3 4; do
    DIR="$ROOT/crema_avf_seed${SEED}_fold${FOLD}_train_v1"

    if "$PY" - "$DIR" "$SEED" "$FOLD" <<'PY'
import json, sys
from pathlib import Path

d = Path(sys.argv[1])
seed = int(sys.argv[2])
fold = int(sys.argv[3])
p = d / "summary.json"

ok = False
if p.is_file():
    x = json.loads(p.read_text())
    identity = json.loads((d / "identity.json").read_text())
    ok = (
        x.get("status") == "validation_pilot_complete"
        and identity["config"]["seed"] == seed
        and identity["config"]["fold"] == fold
        and x.get("test_evaluated") is False
        and (d / "best.pt").is_file()
        and (d / "validation_predictions.npz").is_file()
    )
raise SystemExit(0 if ok else 1)
PY
    then
        echo "SKIP COMPLETE seed=$SEED fold=$FOLD" | tee -a "$LOG"
        continue
    fi

    echo "START seed=$SEED fold=$FOLD" | tee -a "$LOG"
    "$PY" -u "$DIR/train.py" 2>&1 | tee -a "$LOG"
    echo "COMPLETE seed=$SEED fold=$FOLD" | tee -a "$LOG"
done

echo "=== SEED $SEED ALL FIVE FOLDS COMPLETE ===" | tee -a "$LOG"
