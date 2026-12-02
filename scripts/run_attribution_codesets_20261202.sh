#!/usr/bin/env bash
# Attribution concepts with complete same-quantity NPU code sets (sensitivity to the 28 Nov
# reviewed concepts). Aggregates existing IG only: no explanations, restrictions or training.
# Writes its own summary directory and download; the original summaries and zip are untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
root="${OPERA_RECOVERY_ROOT:-data/cutoff_recovery_20261121}"
config=opera/configs/attribution_analysis.codesets_20261202.yaml
reviewed="$root/final_interpretation/attributions/summary_365d_reviewed_20261128"
summary="$root/final_interpretation/attributions/summary_365d_codesets_20261202"
python scripts/check_results_resources.py --minimum-free-gib 96 --require-no-coordinator
# Same attribution run and bin metadata as the 28 Nov review; only concept code lists differ.
python - "$root" "$config" <<'PY'
import hashlib, json, sys, yaml
from pathlib import Path
root, config = Path(sys.argv[1]), Path(sys.argv[2])
w = root/'final_interpretation'
r = json.loads(Path('docs/attribution_mapping_review_20261128.json').read_text())
for path, key in [(w/'attribution.yaml', 'source_configuration_sha256'),
                  (w/'attributions/lab_bin_counts.json', 'lab_bin_counts_sha256')]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != r[key]:
        raise SystemExit(f'Attribution inputs differ from the 28 Nov review: {path}')
old = yaml.safe_load(Path('opera/configs/attribution_analysis.reviewed_20261128.yaml').read_text())
new = yaml.safe_load(config.read_text())
strip = lambda d: {k: v for k, v in d.items() if k not in ('concepts', 'mapping_review')}
if strip(old) != strip(new) or len(old['concepts']) != len(new['concepts']):
    raise SystemExit('Configuration differs beyond the concept code lists')
for a, b in zip(old['concepts'], new['concepts']):
    if {k: v for k, v in a.items() if k != 'codes'} != {k: v for k, v in b.items() if k != 'codes'} \
            or not set(a['codes']) <= set(b['codes']):
        raise SystemExit(f'Concept {a["name"]} changed beyond added codes')
bins = json.loads((w/'attributions/lab_bin_counts.json').read_text())
added = sorted({c.split('//')[1] for a, b in zip(old['concepts'], new['concepts'])
                for c in set(b['codes']) - set(a['codes'])})
absent = [c for c in added if c not in bins]
print('Added codes:', added, '| without bin metadata (ignored by the bin rule):', absent or 'none')
PY
python -u -m opera.run.summarise_attributions \
  --input-dir "$root/final_interpretation/attributions" \
  --config "$config" --horizon-days 365 --output-dir "$summary"
# What changed: carriers per concept (summed over outcomes) and matched token types.
python - "$reviewed" "$summary" <<'PY'
import sys
import pandas as pd
old, new = (pd.read_csv(f'{d}/attribution_concepts.csv') for d in sys.argv[1:3])
cmp = (old.groupby('concept').n_carriers.max().rename('carriers_28nov').to_frame()
       .join(new.groupby('concept').n_carriers.max().rename('carriers_2dec')))
cmp = cmp[cmp.carriers_28nov.ne(cmp.carriers_2dec)]
print('Concepts whose carriers changed (largest per outcome):'); print(cmp.to_string())
cov = pd.read_csv(f'{sys.argv[2]}/attribution_concept_coverage.csv')
print(cov.loc[cov.concept.isin(cmp.index), ['concept', 'n_token_types_matched', 'coverage_status']].to_string(index=False))
PY
python scripts/package_interpretation_aggregates.py --root "$root" --summary-dir "$summary" \
  --zip-name download_attribution_codesets_20261202.zip
