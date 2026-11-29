#!/usr/bin/env bash
# Exploratory post-test reading check (R_EA_GATE); pre-specified in
# docs/READING_GATE_CHECK_20261129.md. Run inside an existing allocation as
# `bash scripts/run_reading_gate_check.sh <stage>`; never submits jobs, never
# changes registered fits, configs, aliases or the lock.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPERA_ANALYSIS_WORKERS=1 OPERA_SUMMARY_WORKERS=1
export MPLBACKEND=Agg OPERA_THESIS_STYLE=1 OPERA_PAPER_FIGURE_MARK="" OPERA_PAPER_EXPORT_PLOT_STATE=1
unset OPERA_ANALYSIS_CHECKPOINT_DIR
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
mkdir -p logs
stamp="$(date +%Y%m%d_%H%M%S)"
case "${1:-status}" in
  prepare)
    # CPU only, seconds: clone the corrected R_EA job with the three reading settings.
    python -u -m opera.run.reading_gate_check prepare --root "$root" \
      | tee "logs/reading_gate_prepare_${stamp}.json" ;;
  fit)
    # One GPU: train + evaluate tuning/held_out (as one R_EA fit), then the
    # held-out functional-attention export (gates, entropy) for R_EA_GATE.
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.reading_gate_check fit --root "$root" 2>&1 \
      | tee -a "logs/reading_gate_fit_${stamp}.log" ;;
  attention)
    # Resume only the attention export (GPU) if fit stopped after evaluation.
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.reading_gate_check attention --root "$root" 2>&1 \
      | tee -a "logs/reading_gate_attention_${stamp}.log" ;;
  status)
    python -m opera.run.reading_gate_check status --root "$root" ;;
  results)
    # High-RAM CPU allocation: paired contrasts in the corrected results machinery, then package.
    python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
    python -u -m opera.run.reading_gate_check results --root "$root" 2>&1 \
      | tee -a "logs/reading_gate_results_${stamp}.log" ;;
  package)
    python -u -m opera.run.reading_gate_check package --root "$root" ;;
  *) echo 'Use: prepare | fit | attention | status | results | package' >&2; exit 2 ;;
esac
