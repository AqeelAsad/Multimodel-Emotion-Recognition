#!/usr/bin/env bash
set -euo pipefail

PY="/home/Asad/miniconda3/envs/phd_research/bin/python"
JOB="/data_sata/Asad/Papers Work/AV_Emotion_Paper1/iemocap_phase6_outer_test_final_v1"
RUN="$JOB/run_once.py"
EXPECTED_SHA="dff332501c15e9c256c1192f5cbb9c4a974e717ccee75d64b42c9fc8b3b6618c"

exec 9>"$JOB/.gpu_wait_controller.lock"

if ! flock -n 9; then
    echo "STOP: aik GPU waiting controller pehle se active hai"
    exit 1
fi

ACTUAL_SHA=$(sha256sum "$RUN" | awk '{print $1}')

if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    echo "STOP: evaluator hash mismatch"
    exit 1
fi

echo "Evaluator hash verified."
echo "Waiting for a GPU with at least 6 GiB free memory..."

while true; do
    if [ -e "$JOB/summary.json" ]; then
        echo "STOP: evaluation already complete"
        exit 0
    fi

    if [ -e "$JOB/ONE_TIME_RUN_STARTED.json" ]; then
        echo "STOP: one-time evaluator already started"
        pgrep -af "$RUN" || true
        exit 1
    fi

    GPU_INDEX=$(
        nvidia-smi \
          --query-gpu=index,memory.free \
          --format=csv,noheader,nounits |
        awk -F',' '
          {
            gsub(/ /,"",$1)
            gsub(/ /,"",$2)
            if ($2 >= 6000 && $2 > best) {
              best=$2
              gpu=$1
            }
          }
          END {
            if (gpu != "") print gpu
          }
        '
    )

    if [ -n "$GPU_INDEX" ]; then
        FREE_MIB=$(
            nvidia-smi \
              --query-gpu=index,memory.free \
              --format=csv,noheader,nounits |
            awk -F',' -v target="$GPU_INDEX" '
              {
                gsub(/ /,"",$1)
                gsub(/ /,"",$2)
                if ($1 == target) print $2
              }
            '
        )

        echo "GPU selected: physical index=$GPU_INDEX, free=${FREE_MIB} MiB"
        echo "Starting locked one-time outer-test evaluator..."

        exec env CUDA_VISIBLE_DEVICES="$GPU_INDEX" \
            "$PY" -u "$RUN"
    fi

    echo "$(date --iso-8601=seconds): GPU unavailable; checking again in 60 seconds"
    sleep 60
done
