#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "STOP: nvidia-smi not found"
  exit 1
fi

echo "Waiting for a GPU with at least 6 GiB free..."
while true; do
  PICK=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F',' '$2+0 >= 6144 {gsub(/ /,"",$1); print $1; exit}')
  if [ -n "${PICK:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$PICK"
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$PICK" | head -n1)
    echo "GPU SELECTED: physical_index=$PICK free_MiB=$FREE"
    break
  fi
  echo "$(date --iso-8601=seconds) no suitable GPU; checking again in 60 seconds"
  sleep 60
done

exec "/home/Asad/miniconda3/envs/phd_research/bin/python" -u controller.py
