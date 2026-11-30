import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('check_story_grid',
    Path(__file__).resolve().parents[1] / 'scripts/check_story_grid_export.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(root):
    tables = root / 'ready/tables'
    tables.mkdir(parents=True)
    status = {'clinical': {'status': 'complete', 'flipi2_endpoint': 'overall_survival'},
              'embeddings': {'status': 'complete'}}
    for family in ['joint', 'opera']:
        models = [f'{family}_{i}' for i in range(3)]
        pd.DataFrame({'model': models}).to_csv(tables / f'embedding_grids_{family}_meta.csv', index=False)
        rows = [{'model': m, 'layer': layer, 'value': 1.} for m in models
                for layer in ['count', 'disease', 'ipi', 'mortality', 'predicted']]
        pd.DataFrame(rows).to_csv(tables / f'embedding_grids_{family}.csv.gz', index=False)
        status['embeddings'][family] = {'prediction_sources': {
            m: f'/run/{m}/held_out/direct_cr_predictions.parquet' for m in models}}
    (root / 'story_status.json').write_text(json.dumps(status))
    return tables


def test_verifier_checks_actual_layers_not_just_complete_receipt(tmp_path):
    tables = fixture(tmp_path)
    assert module.check(tmp_path)['status'] == 'passed'
    grid = tables / 'embedding_grids_joint.csv.gz'
    frame = pd.read_csv(grid)
    frame = frame[~(frame.model.eq('joint_0') & frame.layer.eq('predicted'))]
    frame.to_csv(grid, index=False)
    with pytest.raises(ValueError, match='missing predicted'):
        module.check(tmp_path)


def test_verifier_rejects_stale_metrics(tmp_path):
    tables = fixture(tmp_path)
    (tables / 'embedding_neighbourhood_joint.csv').write_text('old')
    with pytest.raises(ValueError, match='obsolete metrics'):
        module.check(tmp_path)
