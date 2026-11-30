import importlib.util
import json
from pathlib import Path

import pandas as pd
import yaml

from opera.evaluation.clinical_km_splits import km_splits
from opera.run.finish_story_inputs import (refresh_discrimination, _survival_paths,
                                         _clinical_analysis, _score_config, flipi2_os_config)
import pytest


def test_flipi2_patch_supports_expanded_registry_recipe_without_mutating_source():
    source = {'native_endpoints': {}, 'index_endpoint': 'shared', 'scores': [
        {'id': 'index_flipi2_all_native', 'score_label': 'FLIPI2',
         'group_column': 'registry_group_hash', 'cohorts': ['FL'], 'model': 'R_EA',
         'outcome': 'treatment_failure', 'horizons_days': [365],
         'endpoint_role': 'native'},
        {'id': 'mipi_native', 'score_label': 'MIPI', 'outcome': 'treatment_failure'}]}
    patched = flipi2_os_config(source)
    assert source['scores'][0]['outcome'] == 'treatment_failure'
    assert patched['scores'][0]['outcome'] == 'overall_survival'
    assert patched['scores'][0]['horizon_days'] == 365
    assert patched['scores'][0]['group_column'] == 'registry_group_hash'
    assert patched['scores'][1] == source['scores'][1]
    assert patched['native_endpoints'] == {}


def test_flipi2_patch_supports_template_and_does_not_match_flipi():
    patched = flipi2_os_config({'native_endpoints': {'FLIPI2': {'outcome': 'treatment_failure'}},
                               'scores': [{'score_label': 'FLIPI', 'outcome': 'treatment_failure'}]})
    assert patched['native_endpoints']['FLIPI2']['outcome'] == 'overall_survival'
    assert patched['scores'][0]['outcome'] == 'treatment_failure'
    with pytest.raises(ValueError, match='No explicitly identified FLIPI2'):
        flipi2_os_config({'scores': [{'score_label': 'FLIPI'}]})


def test_story_accepts_actual_flat_adapted_clinical_workspace(tmp_path):
    (tmp_path / 'analysis.yaml').write_text('{}')
    (tmp_path / 'clinical_scores.yaml').write_text('scores: []')
    assert _clinical_analysis(tmp_path) == tmp_path / 'analysis.yaml'
    assert _score_config(tmp_path, None) == tmp_path / 'clinical_scores.yaml'


def test_story_retains_legacy_clinical_workspace_support(tmp_path):
    (tmp_path / 'analysis_inventory').mkdir()
    (tmp_path / 'analysis_inventory/analysis.yaml').write_text('{}')
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/scores.yaml').write_text('scores: []')
    assert _clinical_analysis(tmp_path) == tmp_path / 'analysis_inventory/analysis.yaml'
    assert _score_config(tmp_path, None) == tmp_path / 'configs/scores.yaml'


def test_story_survival_selects_adapted_opera_among_other_architectures(tmp_path):
    bundle = tmp_path / 'adapted_fits'
    bundle.mkdir()
    rows = []
    for name in ('J', 'R', 'R_AB'):
        directory = f'EA/seed42/{name}_hash'
        rows.append({'name': f'seed42/EA/{name}', 'run_directory': directory})
        prediction = tmp_path / 'predictions' / directory / 'held_out/direct_cr_predictions.parquet'
        prediction.parent.mkdir(parents=True)
        prediction.touch()
    (bundle / 'bundle.json').write_text(json.dumps({'runs': rows}))
    found, = _survival_paths(tmp_path)
    assert found.parent.parent.name == 'R_hash'


def test_km_exports_exact_renderer_groups_and_risk_counts():
    patients = pd.DataFrame(dict(time_days=[30., 100., 200., 500.], event=[1, 0, 1, 0],
                                 model_risk=[.1, .1, .4, .8], ipi_group=['Low', 'Low', 'High', 'High'],
                                 model_group=['Low', 'Low', 'High', 'High']))
    spec = dict(id='index', horizon_days=365, group_order=['Low', 'High'],
                cutoff_rule='cohort_size_matched')
    curves, summary = km_splits(patients, spec)
    matched = pd.DataFrame(summary).query("display == 'model_equal_size'")
    assert matched.set_index('group').n.to_dict() == {'Low': 2, 'High': 2}
    at_zero = pd.DataFrame(curves).query("display == 'model_equal_size' and time_days == 0")
    assert at_zero.set_index('group').at_risk.to_dict() == {'Low': 2, 'High': 2}
    # A frozen-threshold display must not be relabelled as equal-size.
    spec['cutoff_rule'] = 'size_matched'
    curves, _ = km_splits(patients, spec)
    assert 'model_equal_size' not in {r['display'] for r in curves}


def test_km_grid_exports_exact_risk_table_ticks_between_weekly_points():
    patients = pd.DataFrame(dict(time_days=[182.25, 364.5, 500.], event=[0, 0, 0],
                                 model_risk=[.1, .2, .3], ipi_group=['Low'] * 3))
    spec = dict(id='index', horizon_days=365, group_order=['Low'])
    curves, _ = km_splits(patients, spec)
    index = pd.DataFrame(curves).query("display == 'index'").set_index('time_days')
    assert index.loc[182.5, 'at_risk'] == 2
    assert index.loc[365., 'at_risk'] == 1


def test_story_discrimination_uses_patched_recipe_and_expanded_scores(tmp_path, monkeypatch):
    import opera.run.render_clinical_score_panels as renderer
    import opera.run.launch_adapted_clinical_comparison as launcher
    metadata = tmp_path / 'metadata.csv'
    pd.DataFrame({'subject_id': [1]}).to_csv(metadata, index=False)
    analysis = tmp_path / 'analysis.yaml'
    analysis.write_text(yaml.safe_dump({'patient_metadata': str(metadata)}))
    recipe = tmp_path / 'patched.yaml'
    recipe.write_text(yaml.safe_dump({'native_endpoints': {'FLIPI2': {'outcome': 'overall_survival'}}}))
    captured = {}
    def expand(config, frame):
        assert config['native_endpoints']['FLIPI2']['outcome'] == 'overall_survival'
        assert frame.subject_id.tolist() == ['1']
        return [{'id': 'flipi2_native', 'outcome': 'overall_survival'}]
    def discrimination(spec, scores, frame, output):
        captured['scores'] = scores
        pd.DataFrame(scores).to_csv(output, index=False)
    monkeypatch.setattr(renderer, 'expand_index_scores', expand)
    monkeypatch.setattr(launcher, 'discrimination', discrimination)
    output = tmp_path / 'clinical_discrimination.csv'
    refresh_discrimination(analysis, recipe, output)
    assert pd.read_csv(output).outcome.tolist() == ['overall_survival']
    assert captured['scores'][0]['id'] == 'flipi2_native'


def test_discovery_skips_internal_patient_trees_and_reads_epoch_evidence(tmp_path):
    spec = importlib.util.spec_from_file_location('control_discovery',
        Path(__file__).resolve().parents[1] / 'scripts/inventory_paper_controls.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run = tmp_path / 'models' / 'pretrain20'
    run.mkdir(parents=True)
    (run / 'metrics.csv').write_text('epoch,val/loss\n0,1.2\n19,.8\n')
    (run / 'epoch_020.ckpt').write_bytes(b'not a checkpoint; must not be loaded')
    private = tmp_path / 'prepared_INTERNAL'
    private.mkdir()
    (private / 'metrics.csv').write_text('private')
    result = module.inventory([tmp_path], 10)
    assert len(result['candidates']) == 2
    metric, = [r for r in result['candidates'] if r['path'].endswith('metrics.csv')]
    assert metric['max_logged_epoch'] == 19
    assert metric['last_logged_metrics']['val/loss'] == '.8'
    assert not result['truncated']
