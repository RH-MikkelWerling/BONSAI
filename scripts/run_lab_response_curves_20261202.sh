#!/usr/bin/env bash
# Per-bin laboratory response curves for more test-outcome pairs. Reads existing attributions
# only (no model, no explanations); aggregates only. About as long as loading the attributions.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
python -u -m opera.run.export_lab_response_curves --root "$root"
