#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="/home/Asad/miniconda3/envs/phd_research/bin/python"
exec "$PY" -u train.py
