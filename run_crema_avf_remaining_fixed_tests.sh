#!/usr/bin/env bash
set -euo pipefail

ROOT="/data_sata/Asad/Papers Work/AV_Emotion_Paper1"
PY="$ROOT/tools/avfmae_compat_env/bin/python"
CENTRAL="$ROOT/CHATGPT_OUTPUTS"
MASTER="$CENTRAL/avf_seeds1_2_fixed_test.log"

mkdir -p "$CENTRAL"
cd "$ROOT"

echo "=== AVF SEEDS 1–2 FIXED TEST START ===" | tee -a "$MASTER"

for SEED in 1 2; do
    DIR="$ROOT/crema_avf_seed${SEED}_fixed_test_v1"

    if [ -f "$DIR/summary.json" ]; then
        if "$PY" - "$DIR/summary.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
raise SystemExit(
    0 if x.get("status")=="fixed_five_fold_test_complete" else 1
)
PY
        then
            echo "SKIP COMPLETE seed=$SEED" | tee -a "$MASTER"
        else
            echo "START seed=$SEED" | tee -a "$MASTER"
            "$PY" -u "$DIR/evaluate.py" 2>&1 | tee -a "$MASTER"
        fi
    else
        echo "START seed=$SEED" | tee -a "$MASTER"
        "$PY" -u "$DIR/evaluate.py" 2>&1 | tee -a "$MASTER"
    fi

    cp "$DIR/summary.json" \
       "$CENTRAL/crema_avf_seed${SEED}_fixed_test_summary.json"

    echo "COMPLETE seed=$SEED" | tee -a "$MASTER"
done

"$PY" - <<'PY'
from pathlib import Path
from datetime import datetime
import json, shutil

root = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
central = root/"CHATGPT_OUTPUTS"
files = [
    central/"crema_avf_seed1_fixed_test_summary.json",
    central/"crema_avf_seed2_fixed_test_summary.json",
]

latest = central/"latest_summary.txt"
with latest.open("w") as f:
    f.write("AVF SEEDS 1 AND 2 FIXED TEST RESULTS\n")
    f.write("="*70+"\n\n")
    for p in files:
        f.write("FILE: "+p.name+"\n")
        f.write("-"*70+"\n")
        f.write(p.read_text())
        f.write("\n\n")

stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
archive=central/f"avf_seeds1_2_fixed_test_{stamp}.txt"
shutil.copy2(latest,archive)

print("LATEST SUMMARY:",latest)
print("ARCHIVE:",archive)
PY

echo "=== AVF SEEDS 1–2 FIXED TEST COMPLETE ===" | tee -a "$MASTER"
