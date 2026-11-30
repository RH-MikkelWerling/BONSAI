#!/usr/bin/env bash
# Matched encoder learning-rate refit (J_L_LR01, J_OA_OWN_L_LR01: cohort models at the
# national/adapted encoder rate, 0.1 x); pre-specified in docs/LR_MATCHED_CHECK_20261130.md.
# Run inside an existing allocation as `bash scripts/run_lr_matched_check_20261130.sh <stage>`;
# never submits jobs, never changes registered fits, configs, aliases or the lock.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPERA_ANALYSIS_WORKERS=1 OPERA_SUMMARY_WORKERS=1
export MPLBACKEND=Agg OPERA_THESIS_STYLE=1 OPERA_PAPER_FIGURE_MARK="" OPERA_PAPER_EXPORT_PLOT_STATE=1
unset OPERA_ANALYSIS_CHECKPOINT_DIR
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
stage="${1:-status}"
shift || true
mkdir -p logs
stamp="$(date +%Y%m%d_%H%M%S)"
case "$stage" in
  prepare)
    # CPU, about a minute: clone the corrected J_L and J_OA_OWN_L jobs at encoder rate 0.1.
    python -u -m opera.run.lr_matched_check_20261130 prepare --root "$root" \
      | tee "logs/lr_matched_prepare_${stamp}.json" ;;
  fit)
    # One GPU per allocation. Run on two allocations to fit both in parallel; claims
    # prevent duplicate work. Optional: --model J_L_LR01 | --model J_OA_OWN_L_LR01.
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.lr_matched_check_20261130 fit --root "$root" "$@" 2>&1 \
      | tee -a "logs/lr_matched_fit_${stamp}_$$.log" ;;
  status)
    python -m opera.run.lr_matched_check_20261130 status --root "$root" ;;
  results)
    # High-RAM CPU allocation, no other results coordinator: paired contrasts, then package.
    export CUDA_VISIBLE_DEVICES=''
    python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
    set +e
    python -u -m opera.run.lr_matched_check_20261130 results --root "$root" 2>&1 \
      | tee -a "logs/lr_matched_results_${stamp}.log"
    code="${PIPESTATUS[0]}"
    set -e
    exit "$code" ;;
  package)
    export CUDA_VISIBLE_DEVICES=''
    python -u -m opera.run.lr_matched_check_20261130 package --root "$root" ;;
  *) echo 'Use: prepare | fit [--model M] | status | results | package' >&2; exit 2 ;;
esac
