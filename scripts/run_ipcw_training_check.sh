#!/usr/bin/env bash
# Exploratory IPCW-training sensitivity check (R_EA_IPCW, XP_IPCW); pre-specified
# in docs/IPCW_TRAINING_CHECK_20261129.md. Run inside an existing allocation as
# `bash scripts/run_ipcw_training_check.sh <stage>`; never submits jobs, never
# changes registered fits, configs, aliases or the lock.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPERA_ANALYSIS_WORKERS=1 OPERA_SUMMARY_WORKERS=1
export MPLBACKEND=Agg OPERA_THESIS_STYLE=1 OPERA_PAPER_FIGURE_MARK="" OPERA_PAPER_EXPORT_PLOT_STATE=1
unset OPERA_ANALYSIS_CHECKPOINT_DIR
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
xp_args=()
if [[ -n "${OPERA_IPCW_XP_TABULAR_DIR:-}" ]]; then xp_args=(--xp-tabular-dir "$OPERA_IPCW_XP_TABULAR_DIR"); fi
mkdir -p logs
stamp="$(date +%Y%m%d_%H%M%S)"
case "${1:-status}" in
  prepare)
    # CPU, about a minute (hashes the pooled feature matrix): clone the corrected
    # R_EA job with censoring_weights=ipcw and every registered XP fit.
    python -u -m opera.run.ipcw_training_check prepare --root "$root" ${xp_args[@]+"${xp_args[@]}"} \
      | tee "logs/ipcw_training_prepare_${stamp}.json" ;;
  fit)
    # One GPU: R_EA_IPCW train + evaluate tuning/held_out, then the XP_IPCW fits (CPU).
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.ipcw_training_check fit --root "$root" 2>&1 \
      | tee -a "logs/ipcw_training_fit_${stamp}.log" ;;
  fit-neural)
    # One GPU: only R_EA_IPCW.
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.ipcw_training_check fit-neural --root "$root" 2>&1 \
      | tee -a "logs/ipcw_training_fit_neural_${stamp}.log" ;;
  fit-tabular)
    # CPU only: XP_IPCW fits. Several shells may run this at once (per-cell locks).
    python -u -m opera.run.ipcw_training_check fit-tabular --root "$root" 2>&1 \
      | tee -a "logs/ipcw_training_fit_tabular_${stamp}_$$.log" ;;
  status)
    python -m opera.run.ipcw_training_check status --root "$root" ;;
  results)
    # High-RAM CPU allocation: paired contrasts in the corrected results machinery, then package.
    python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
    python -u -m opera.run.ipcw_training_check results --root "$root" "${@:2}" 2>&1 \
      | tee -a "logs/ipcw_training_results_${stamp}.log" ;;
  package)
    python -u -m opera.run.ipcw_training_check package --root "$root" "${@:2}" ;;
  *) echo 'Use: prepare | fit | fit-neural | fit-tabular | status | results | package' >&2; exit 2 ;;
esac
