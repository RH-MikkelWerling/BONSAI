#!/usr/bin/env bash
# Aggregate existing IG only. Preserve original recipes, caches and summaries.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
python - "$root" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);w=root/'final_interpretation'
r=json.loads(Path('docs/attribution_mapping_review_20261128.json').read_text())
for path,key in [(w/'attribution.yaml','source_configuration_sha256'),
                 (w/'attributions/lab_bin_counts.json','lab_bin_counts_sha256'),
                 (Path('opera/configs/attribution_analysis.reviewed_20261128.yaml'),'reviewed_configuration_sha256')]:
    if hashlib.sha256(path.read_bytes()).hexdigest()!=r[key]:
        raise ValueError(f'Review identity differs: {path}')
print('Mapping review matches the frozen recipe and saved bin metadata.')
PY
summary="$root/final_interpretation/attributions/summary_365d_reviewed_20261128"
python -u -m opera.run.summarise_attributions \
  --input-dir "$root/final_interpretation/attributions" \
  --config opera/configs/attribution_analysis.reviewed_20261128.yaml \
  --horizon-days 365 --output-dir "$summary"
python scripts/package_interpretation_aggregates.py --root "$root" --summary-dir "$summary"
