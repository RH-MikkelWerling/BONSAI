import importlib.util
from pathlib import Path
import json

spec = importlib.util.spec_from_file_location('tabular_recovery',
    Path(__file__).resolve().parents[1] / 'scripts/audit_tabular_inference_recovery.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def test_ignores_analysis_patient_caches_and_reaches_actual_model_outputs(tmp_path):
    cache = tmp_path / 'analysis/cache_INTERNAL'
    cache.mkdir(parents=True)
    for i in range(20):
        (cache / f'batch_{i}.pkl').write_bytes(b'not a model')
    tab = tmp_path / 'tabular_runs/seed42'
    tab.mkdir(parents=True)
    (tab / 'pipeline.joblib').write_bytes(b'not loaded')
    (tab / 'xgboost_metadata.json').write_text(json.dumps({'tune_params': {'max_depth': 3}}))
    result = m.inventory([tmp_path], limit=3)
    assert not result['truncated']
    assert result['metadata_files'] == 1
    assert result['candidate_serialized_files'] == [{'path': str(tab / 'pipeline.joblib'), 'bytes': 10}]
