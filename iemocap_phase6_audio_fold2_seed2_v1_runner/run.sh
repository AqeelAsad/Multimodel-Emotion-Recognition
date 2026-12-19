#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec "/home/Asad/miniconda3/envs/phd_research/bin/python" -u train.py
