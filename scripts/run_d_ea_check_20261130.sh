#!/usr/bin/env bash
# Adapted-encoder disease-pooled models (D_EA: one model per outcome pooled across diseases, from
# the adapted encoder; the sequence-model twin of pooled XGBoost); pre-specified in
# docs/D_EA_CHECK_20261130.md. Run inside an existing allocation as
# `bash scripts/run_d_ea_check_20261130.sh <stage>`; never submits jobs, never changes registered
# fits, configs, aliases or the lock.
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
    # CPU, a few minutes: verify the J_L -> D_L narrowing, then clone J_EA into 69 D_EA jobs.
    python -u -m opera.run.d_ea_check_20261130 prepare --root "$root" \
      | tee "logs/d_ea_prepare_${stamp}.json" ;;
  fit)
    # One GPU per allocation; run on as many allocations as are free. Each worker claims
    # pending fits until none remain. Optional: --max-jobs N, --outcome O1 O2 ...
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.d_ea_check_20261130 fit --root "$root" "$@" 2>&1 \
      | tee -a "logs/d_ea_fit_${stamp}_$$.log" ;;
  status)
    python -m opera.run.d_ea_check_20261130 status --root "$root" ;;
  results)
    # High-RAM CPU allocation, no other results coordinator: paired contrasts, then package.
    export CUDA_VISIBLE_DEVICES=''
    python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
    set +e
    python -u -m opera.run.d_ea_check_20261130 results --root "$root" 2>&1 \
      | tee -a "logs/d_ea_results_${stamp}.log"
    code="${PIPESTATUS[0]}"
    set -e
    exit "$code" ;;
  package)
    export CUDA_VISIBLE_DEVICES=''
    python -u -m opera.run.d_ea_check_20261130 package --root "$root" ;;
  *) echo 'Use: prepare | fit [--max-jobs N] [--outcome O ...] | status | results | package' >&2; exit 2 ;;
esac
