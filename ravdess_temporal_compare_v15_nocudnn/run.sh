#!/usr/bin/env bash
set -euo pipefail
PACKAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-/data_sata/Asad/Papers Work/AV_Emotion_Paper1}"
cd "$PACKAGE"
exec 9>"$PACKAGE/.run.lock"
flock -n 9 || { echo 'RAVDESS V15 already running'; exit 1; }
sha256sum -c SHA256SUMS
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" CUBLAS_WORKSPACE_CONFIG=:4096:8
PY="$ROOT/iemocap_wavlm_pilot_v5/.venv/bin/python"
CHOSEN=""
for candidate in phd_research base; do
 if conda run --no-capture-output -n "$candidate" "$PY" -c 'import torch,numpy; assert torch.cuda.is_available(); assert torch.__version__.split("+")[0]=="2.2.2"; assert numpy.__version__=="1.26.4"'; then
  CHOSEN="$candidate"; break
 fi
done
test -n "$CHOSEN"
conda run --no-capture-output -n "$CHOSEN" "$PY" -u "$PACKAGE/smoke.py" > "$PACKAGE/smoke.log" 2>&1 || { cat "$PACKAGE/smoke.log"; exit 1; }
tail -n 1 "$PACKAGE/smoke.log"
conda run --no-capture-output -n "$CHOSEN" "$PY" -u "$PACKAGE/runner.py" --root "$ROOT"
echo 'RAVDESS V15 full/no-conv comparison complete.'
