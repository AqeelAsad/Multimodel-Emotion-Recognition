#!/usr/bin/env bash
set -euo pipefail

ROOT="/data_sata/Asad/Papers Work/AV_Emotion_Paper1"
PY="/home/Asad/miniconda3/envs/phd_research/bin/python"
SEED="${1:?seed required}"

echo "SEED ${SEED} STARTED: $(date --iso-8601=seconds)"
echo "HOST: $(hostname)"

for FOLD in 0 1 2 3 4; do
    DIR="$ROOT/crema_avf_official_recipe_seed${SEED}_fold${FOLD}_v2"
    SUMMARY="$DIR/summary.json"

    if [ -f "$SUMMARY" ]; then
        STATUS=$("$PY" - "$SUMMARY" "$SEED" "$FOLD" <<'CHECK'
import json, sys
p, seed, fold = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = json.load(open(p))
ok = (
    d.get("status") == "validation_pilot_complete"
    and d.get("seed") == seed
    and d.get("fold") == fold
)
print("complete" if ok else "incompatible")
CHECK
)
        if [ "$STATUS" = "complete" ]; then
            echo "SKIP completed seed=${SEED} fold=${FOLD}"
            continue
        fi
        if [ "$STATUS" = "incompatible" ]; then
            echo "STOP: incompatible summary in $DIR"
            exit 1
        fi
    fi

    echo "START seed=${SEED} fold=${FOLD} time=$(date --iso-8601=seconds)"

    bash "$DIR/run.sh"

    "$PY" "$ROOT/crema_avf_official_recipe_multiseed_v2/repair_completed_summary.py" "$DIR" "$SEED" "$FOLD"

    if [ ! -f "$SUMMARY" ]; then
        echo "FAILED: summary missing seed=${SEED} fold=${FOLD}"
        exit 1
    fi

    "$PY" - "$SUMMARY" <<'SHOW'
import json, sys
d = json.load(open(sys.argv[1]))
v = d["validation"]
print(
    f"COMPLETE seed={d['seed']} fold={d['fold']} "
    f"best_epoch={d['best_epoch']} "
    f"WA={100*v['WA']:.3f}% "
    f"UAR={100*v['UAR']:.3f}% "
    f"macro_F1={100*v['macro_F1']:.3f}%"
)
SHOW
done

"$PY" - "$ROOT" "$SEED" <<'FINAL'
from pathlib import Path
from datetime import datetime
import hashlib, json, sys

root = Path(sys.argv[1])
seed = int(sys.argv[2])
rows = []

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

for fold in range(5):
    folder = root / f"crema_avf_official_recipe_seed{seed}_fold{fold}_v2"
    summary_file = folder / "summary.json"
    d = json.loads(summary_file.read_text())
    rows.append({
        "fold": fold,
        "best_epoch": d["best_epoch"],
        "validation": d["validation"],
        "best_checkpoint_sha256": sha(folder / "best.pt"),
        "validation_predictions_sha256":
            sha(folder / "validation_predictions.npz"),
    })

metrics = ("WA", "UAR", "macro_F1", "NLL")
means = {
    metric: sum(r["validation"][metric] for r in rows) / 5
    for metric in metrics
}

summary = {
    "status": "v2_seed_five_fold_validation_complete",
    "seed": seed,
    "folds": rows,
    "fold_mean": means,
    "test_evaluated": False,
    "next_stage":
        "Wait for both seeds, then build V2 three-seed validation ensemble",
}

out = root / f"crema_avf_official_recipe_seed{seed}_validation_v2"
out.mkdir(exist_ok=True)
(out / "summary.json").write_text(json.dumps(summary, indent=2))

text = (
    "=== COPY SUMMARY START ===\n"
    + json.dumps(summary, indent=2)
    + "\n=== COPY SUMMARY END ===\n"
)

central = root / "CHATGPT_OUTPUTS"
central.mkdir(exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
archive = central / f"avf_v2_seed{seed}_validation_{stamp}.txt"
archive.write_text(text)
(central / "latest_summary.txt").write_text(text)

print(text)
print("ARCHIVE:", archive)
FINAL

echo "SEED ${SEED} ALL FIVE FOLDS COMPLETE: $(date --iso-8601=seconds)"
