#!/usr/bin/env bash
# Paper add-ons (29 Nov 2026): R_EA vs S_L / LR contrasts, R_EA/J_EA/XP/X reliability bins,
# FLIPI2 treatment failure for corrected R_EA. Existing corrected forecasts only: never
# submits jobs, trains, runs inference or changes the lock. See docs/PAPER_ADDONS_20261129.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=''
task_root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
mkdir -p logs
stage="${1:-status}"
shift || true
case "$stage" in
  prepare|status|package)
    exec python -u -m opera.run.paper_addons_20261129 "$stage" --root "$task_root" "$@" ;;
  run)
    # Long (paired bootstrap): start under nohup, see the doc. Extra arguments such as
    # `--only reliability flipi2` pass through. The contrast step repeats the 96 GiB,
    # no-other-coordinator check of the registered analyses before it starts.
    python scripts/check_results_resources.py --minimum-free-gib 32
    exec python -u -m opera.run.paper_addons_20261129 run --root "$task_root" "$@" ;;
  *) echo 'Use: prepare | run [--only reliability flipi2 contrasts] | status | package' >&2; exit 2 ;;
esac
