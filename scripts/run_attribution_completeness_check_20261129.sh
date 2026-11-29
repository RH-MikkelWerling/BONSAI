#!/usr/bin/env bash
# Completeness check for the held-out R_EA attributions (aggregates only).
#   bash scripts/run_attribution_completeness_check_20261129.sh diagnose   # why pairs fail
#   bash scripts/run_attribution_completeness_check_20261129.sh include    # summaries keeping every pair
#   bash scripts/run_attribution_completeness_check_20261129.sh package    # zip both for download
# CPU only; reads the existing attribution run, recomputes no gradients.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
attr="$root/final_interpretation/attributions"
diag="$attr/completeness_diagnostics_20261129"
incl="$attr/summary_365d_reviewed_include_incomplete_20261129"
out="${OPERA_ADDON_DOWNLOAD:-$root/download_attribution_completeness_20261129.zip}"
stage="${1:-}"
case "$stage" in
  diagnose)
    python -u -m opera.run.attribution_completeness_diagnostics \
      --input-dir "$attr" --horizon-days 365 --output-dir "$diag" ;;
  include)
    python scripts/check_results_resources.py --minimum-free-gib 48
    python -u -m opera.run.summarise_attributions \
      --input-dir "$attr" \
      --config opera/configs/attribution_analysis.reviewed_20261128.yaml \
      --horizon-days 365 --completeness-policy include --output-dir "$incl" ;;
  package)
    python - "$diag" "$incl" "$out" <<'PY'
import sys, zipfile
from pathlib import Path
diag, incl, out = map(Path, sys.argv[1:])
allowed = {'.csv', '.json'}
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for folder, prefix in ((diag, 'diagnostics'), (incl, 'summary_include_incomplete')):
        if not folder.is_dir():
            raise SystemExit(f'missing {folder}; run its stage first')
        for path in sorted(folder.iterdir()):
            if 'INTERNAL' in path.name or path.suffix not in allowed:
                raise SystemExit(f'refusing non-aggregate file {path}')
            z.write(path, f'{prefix}/{path.name}')
print(out)
PY
    ;;
  *) echo "usage: bash $0 diagnose|include|package" >&2; exit 2 ;;
esac
