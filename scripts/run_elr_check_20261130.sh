#!/usr/bin/env bash
# SUPERSEDED (30 Nov 2026) by scripts/run_lr_matched_check_20261130.sh (matched 0.1 x refit).
# Encoder learning-rate sensitivity (ELR_J, ELR_OAOWN) on corrected forecasts. `fit` trains one
# deferred full-rate cohort fit (GPU) through the recovery queue's claim/receipt path; the other
# stages are CPU only. Never changes registered fits or the lock; never submits jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
unset OPERA_ANALYSIS_CHECKPOINT_DIR
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
mkdir -p logs
stamp="$(date +%Y%m%d_%H%M%S)"
case "${1:-status}" in
  fit)
    # One GPU per allocation: J_ELR10_L on one, J_OA_OWN_ELR10_L on another (claims prevent duplicates).
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.elr_check_20261130 fit --root "$root" --model "${2:?fit needs a model}" 2>&1 \
      | tee -a "logs/elr_check_fit_${2}_${stamp}.log" ;;
  prepare|status|package)
    export CUDA_VISIBLE_DEVICES=''
    python -u -m opera.run.elr_check_20261130 "$1" --root "$root" ;;
  results)
    export CUDA_VISIBLE_DEVICES=''
    # High-RAM CPU allocation: paired contrasts in the corrected results machinery, then package.
    python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
    python -u -m opera.run.elr_check_20261130 results --root "$root" 2>&1 \
      | tee -a "logs/elr_check_results_${stamp}.log" ;;
  *) echo 'Use: fit <J_ELR10_L|J_OA_OWN_ELR10_L> | prepare | results | status | package' >&2; exit 2 ;;
esac
