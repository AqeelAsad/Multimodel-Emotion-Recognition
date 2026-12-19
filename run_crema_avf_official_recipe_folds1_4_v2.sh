#!/usr/bin/env bash
set -euo pipefail

ROOT="/data_sata/Asad/Papers Work/AV_Emotion_Paper1"
CENTRAL="$ROOT/CHATGPT_OUTPUTS"
mkdir -p "$CENTRAL"

STATUS="$CENTRAL/avf_official_recipe_folds1_4_v2_status.txt"

{
  echo "STARTED: $(date --iso-8601=seconds)"
  echo "HOST: $(hostname)"
  echo "FOLDS: 1 2 3 4"
} | tee "$STATUS"

for FOLD in 1 2 3 4; do
  DIR="$ROOT/crema_avf_official_recipe_fold${FOLD}_v2"
  LOG="$ROOT/crema_avf_official_recipe_fold${FOLD}_v2.log"

  if [ -f "$DIR/summary.json" ]; then
    echo "SKIP completed fold=$FOLD" | tee -a "$STATUS"
    continue
  fi

  echo "START fold=$FOLD time=$(date --iso-8601=seconds)" \
    | tee -a "$STATUS"

  if bash "$DIR/run.sh" 2>&1 | tee -a "$LOG"; then
    echo "COMPLETE fold=$FOLD time=$(date --iso-8601=seconds)" \
      | tee -a "$STATUS"

    if [ -f "$DIR/summary.json" ]; then
      {
        echo "=== FOLD $FOLD SUMMARY START ==="
        cat "$DIR/summary.json"
        echo
        echo "=== FOLD $FOLD SUMMARY END ==="
      } > "$CENTRAL/avf_official_recipe_fold${FOLD}_v2_summary.txt"

      cp "$CENTRAL/avf_official_recipe_fold${FOLD}_v2_summary.txt" \
         "$CENTRAL/latest_summary.txt"
    fi
  else
    CODE=$?
    echo "FAILED fold=$FOLD exit=$CODE time=$(date --iso-8601=seconds)" \
      | tee -a "$STATUS"
    exit "$CODE"
  fi
done

STAMP=$(date +%Y%m%d_%H%M%S)
FINAL="$CENTRAL/avf_official_recipe_folds1_4_v2_complete_${STAMP}.txt"

{
  echo "=== V2 FOLDS 1-4 COMPLETION REPORT ==="
  cat "$STATUS"
  for FOLD in 1 2 3 4; do
    SUMMARY="$ROOT/crema_avf_official_recipe_fold${FOLD}_v2/summary.json"
    echo
    echo "=== FOLD $FOLD ==="
    if [ -f "$SUMMARY" ]; then
      cat "$SUMMARY"
    else
      echo "INCOMPLETE"
    fi
  done
} > "$FINAL"

cp "$FINAL" "$CENTRAL/latest_summary.txt"
echo "ALL REQUESTED FOLDS COMPLETE"
echo "LATEST SUMMARY: $CENTRAL/latest_summary.txt"
echo "ARCHIVE: $FINAL"
