#!/usr/bin/env bash
# Pretraining scale and approximate compute (aggregates only, CPU only, read-only).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=''
mkdir -p logs
python -u scripts/report_training_scale.py \
  --root "${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}" \
  --output "logs/training_scale_$(date +%Y%m%d_%H%M%S).json" "$@"
