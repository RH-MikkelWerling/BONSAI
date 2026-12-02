#!/usr/bin/env bash
# Attribution concepts with complete same-quantity NPU code sets (sensitivity to the 28 Nov
# reviewed concepts). Aggregates existing IG only: no explanations, restrictions or training.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
summary="$root/final_interpretation/attributions/summary_365d_codesets_20261202"
python -u -m opera.run.summarise_attributions \
  --input-dir "$root/final_interpretation/attributions" \
  --config opera/configs/attribution_analysis.codesets_20261202.yaml \
  --horizon-days 365 --output-dir "$summary"
python scripts/package_interpretation_aggregates.py --root "$root" --summary-dir "$summary" \
  --zip-name download_attribution_codesets_20261202.zip
