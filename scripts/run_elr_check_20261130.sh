#!/usr/bin/env bash
# Encoder learning-rate sensitivity (ELR_J, ELR_OAOWN) on corrected forecasts; no training,
# no inference, never changes registered fits or the lock. Run inside an existing CPU
# allocation as `bash scripts/run_elr_check_20261130.sh <stage>`; never submits jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=''
unset OPERA_ANALYSIS_CHECKPOINT_DIR
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
mkdir -p logs
stamp="$(date +%Y%m%d_%H%M%S)"
case "${1:-status}" in
  prepare|status|package)
    python -u -m opera.run.elr_check_20261130 "$1" --root "$root" ;;
  results)
    # High-RAM CPU allocation: paired contrasts in the corrected results machinery, then package.
    python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
    python -u -m opera.run.elr_check_20261130 results --root "$root" 2>&1 \
      | tee -a "logs/elr_check_results_${stamp}.log" ;;
  *) echo 'Use: prepare | results | status | package' >&2; exit 2 ;;
esac
