#!/usr/bin/env bash
# Completeness check for the held-out R_EA attributions (aggregates only).
#   bash scripts/run_attribution_completeness_check_20261129.sh diagnose   # why pairs fail
#   bash scripts/run_attribution_completeness_check_20261129.sh include    # summaries keeping every pair
#   bash scripts/run_attribution_completeness_check_20261129.sh status     # what exists / is finished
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
  status)
    for d in "$diag" "$incl"; do
      if [[ -d "$d" ]]; then echo "== $d"; ls -l "$d"; [[ -f "$d/summary_manifest.json" || -f "$d/completeness_overview.json" ]] && echo "   complete" || echo "   INCOMPLETE (no manifest/overview yet)"; else echo "== $d: MISSING"; fi
    done
    ls -l logs/attribution_completeness_* 2>/dev/null | tail -3 ;;
  package)
    python - "$diag" "$incl" "$out" <<'PY'
import sys, zipfile
from pathlib import Path
diag, incl, out = map(Path, sys.argv[1:])
checks = {diag: 'completeness_overview.json', incl: 'summary_manifest.json'}
problems = [f'{d}: missing' if not d.is_dir() else f'{d}: unfinished (no {m})'
            for d, m in checks.items() if not (d / m).is_file()]
if problems:
    raise SystemExit('Not packaged:\n  ' + '\n  '.join(problems) + '\nRun the missing stage(s) first; nothing was written.')
allowed = {'.csv', '.json'}
files = []
for folder, prefix in ((diag, 'diagnostics'), (incl, 'summary_include_incomplete')):
    for path in sorted(folder.iterdir()):
        if 'INTERNAL' in path.name or path.suffix not in allowed:
            raise SystemExit(f'refusing non-aggregate file {path}; nothing was written')
        files.append((path, f'{prefix}/{path.name}'))
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for path, name in files:
        z.write(path, name)
print(f'{out}: {len(files)} files')
PY
    ;;
  *) echo "usage: bash $0 diagnose|include|status|package" >&2; exit 2 ;;
esac
