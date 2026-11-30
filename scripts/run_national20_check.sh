#!/usr/bin/env bash
# Exploratory national-20 pretraining check (J_E_epoch20, R_E_epoch20; optional
# J_EA_epoch20N, R_EA_epoch20N); pre-specified in docs/NATIONAL20_CHECK_20261130.md.
# Run inside an existing allocation as `bash scripts/run_national20_check.sh <stage>`;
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
    # CPU, minutes: check the national-20 checkpoint against the epoch-10 encoder,
    # export it into the cohort vocabulary, clone the J_E/R_E jobs.
    # Needs OPERA_NATIONAL20_CKPT (or --checkpoint); optional OPERA_NATIONAL20_VOCAB.
    python -u -m opera.run.national20_check prepare --root "$root" "$@" \
      | tee "logs/national20_prepare_${stamp}.json" ;;
  fit)
    # One GPU per allocation. Run on two allocations to fit J_E_epoch20 and
    # R_E_epoch20 in parallel; claims prevent duplicate work.
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.national20_check fit --root "$root" "$@" 2>&1 \
      | tee -a "logs/national20_fit_${stamp}.log" ;;
  dapt)
    # OPTIONAL. One GPU, encoder-lane headroom: corrected adaptation recipe from the
    # national-20 encoder; stops after the epoch-10 milestone (add --full for 20).
    python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.national20_check dapt --root "$root" "$@" 2>&1 \
      | tee -a "logs/national20_dapt_${stamp}.log" ;;
  fit-adapted)
    # OPTIONAL. One GPU per allocation; waits for the adapted epoch-10 milestone.
    python scripts/check_results_resources.py --minimum-free-gib 48 --require-no-coordinator --require-free-gpu
    python -u -m opera.run.national20_check fit-adapted --root "$root" "$@" 2>&1 \
      | tee -a "logs/national20_fit_adapted_${stamp}.log" ;;
  status)
    python -m opera.run.national20_check status --root "$root" "$@" ;;
  results)
    # High-RAM CPU allocation, no other results coordinator. Exit 3 while fits are missing.
    python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
    set +e
    python -u -m opera.run.national20_check results --root "$root" "$@" 2>&1 \
      | tee -a "logs/national20_results_${stamp}.log"
    code="${PIPESTATUS[0]}"
    set -e
    exit "$code" ;;
  package)
    python -u -m opera.run.national20_check package --root "$root" "$@" ;;
  *) echo 'Use: prepare | fit | dapt | fit-adapted | status | results | package' >&2; exit 2 ;;
esac
