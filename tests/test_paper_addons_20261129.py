"""Paper add-ons (29 Nov 2026): configuration and aggregate logic on synthetic inputs."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from opera.run import paper_addons_20261129 as addons


def _artifact(tmp, model, split='held_out', seed=42, name=None, **extra):
    path = tmp/f'{name or model}_{split}.parquet'
    path.write_text('x')
    return dict(model=model, split=split, seed=seed, path=str(path), format='direct_cif', **extra)


# -- contrasts ------------------------------------------------------------------------------

def test_contrasts_name_the_three_corrected_models():
    from opera.run.analyse_locked_predictions import models_for
    assert models_for(addons.CONTRASTS) == {'R_EA', 'S_L', 'LR'}
    assert set(addons.CONTRASTS) == {'CORRECTED_R_EA_VS_S_L', 'CORRECTED_R_EA_VS_LR'}


def _recipes(tmp):
    r_ea = _artifact(tmp, 'R_EA', cohort_from_metadata=True)
    old = {**_artifact(tmp, 'R_EA', name='old'), 'model_alias': 'UNCORRECTED_R_EA'}
    core = dict(estimand='cif_ipcw', bootstrap_replicates=1000, bootstrap_seed=2026,
                artifacts=[r_ea, old, _artifact(tmp, 'R_EA', split='tuning'), _artifact(tmp, 'X')])
    ext = dict(estimand='cif_ipcw', bootstrap_replicates=1000, bootstrap_seed=2026, opera_model='J_OA_OWN_L',
               strategy_candidates=['S_L'], extra_contrasts={'EXT_R_EA_VS_X': 'gain(R_EA,X)'},
               recovery_original_analysis='/old/analysis.yaml',
               cell_groups={'subtype_size': dict(provenance='train_only', column='n', bins=[0, 1])},
               artifacts=[copy.deepcopy(r_ea), _artifact(tmp, 'S_L', name='s1'), _artifact(tmp, 'S_L', name='s2'),
                          _artifact(tmp, 'LR'), _artifact(tmp, 'J_EA')])
    return core, ext


def test_contrast_config_binds_corrected_forecasts_like_core_damage(tmp_path):
    core, ext = _recipes(tmp_path)
    config = addons.contrast_config(core, ext, tmp_path/'cells.csv', tmp_path/'contrasts.yaml')
    models = sorted(a['model'] for a in config['artifacts'])
    assert models == ['LR', 'R_EA', 'S_L', 'S_L']
    assert all(a['split'] == 'held_out' and not a.get('model_alias') for a in config['artifacts'])
    assert config['contrast_touch_models'] == ['R_EA'] and config['opera_model'] is None
    assert config['extra_contrasts'] == {} and config['strategy_candidates'] == []
    assert 'recovery_original_analysis' not in config
    assert config['cell_groups']['subtype_size'] == ext['cell_groups']['subtype_size']
    assert config['cell_groups'][addons.MATCHED_GROUP] == dict(
        provenance='train_only', column=addons.MATCHED_COLUMN, values=['yes'], label='yes')
    assert config['cell_metadata'] == str(tmp_path/'cells.csv')


def test_contrast_config_refuses_different_r_ea_or_bootstrap(tmp_path):
    core, ext = _recipes(tmp_path)
    moved = copy.deepcopy(ext)
    moved['artifacts'][0]['path'] = str(tmp_path/'elsewhere.parquet')
    with pytest.raises(ValueError, match='different corrected R_EA'):
        addons.contrast_config(core, moved, tmp_path/'c.csv', tmp_path/'m.yaml')
    other = {**copy.deepcopy(ext), 'bootstrap_seed': 1}
    with pytest.raises(ValueError, match='bootstrap_seed'):
        addons.contrast_config(core, other, tmp_path/'c.csv', tmp_path/'m.yaml')


def _estimates(path, x_cells, lr_cells):
    rows = [dict(split='held_out', seed=42, model=m, cohort=c, outcome=o, horizon_days=h, metric='auc', estimate=.6)
            for m, cells in (('X', x_cells), ('LR', lr_cells)) for c, o, h in cells]
    rows += [dict(split='held_out', seed=42, model='S_L', cohort='FL', outcome='os', horizon_days=30,
                  metric='auc', estimate=.6),
             dict(split='tuning', seed=42, model='X', cohort='FL', outcome='os', horizon_days=30,
                  metric='auc', estimate=.6)]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_tabular_cell_set_requires_x_and_lr_to_agree(tmp_path):
    cells = [('DLBCL', 'os', 30), ('DLBCL', 'os', 365)]
    _estimates(tmp_path/'e.csv', cells, cells)
    assert addons.tabular_cells(tmp_path/'e.csv') == set(cells)
    _estimates(tmp_path/'bad.csv', cells, cells[:1])
    with pytest.raises(ValueError, match='different cells'):
        addons.tabular_cells(tmp_path/'bad.csv')
    metadata = pd.DataFrame(dict(cohort=['DLBCL', 'DLBCL', 'FL'], outcome='os', horizon_days=[30, 365, 30]))
    flagged = addons.with_tabular_cells(metadata, set(cells))
    assert flagged[addons.MATCHED_COLUMN].tolist() == ['yes', 'yes', 'no']


def test_matched_stratum_is_the_equal_cell_mean_over_tabular_cells():
    """The cell group yields the same equal-cell estimand restricted to the O7/T3 cells."""
    from opera.evaluation.secondary_analysis import effect_summaries
    cells = pd.DataFrame([dict(split='held_out', seed=42, cohort='A', outcome=o, horizon_days=365,
                               contrast='CORRECTED_R_EA_VS_S_L', metric='auc', gain=g)
                          for o, g in [('x', .01), ('y', .03), ('z', .20)]])
    draws = cells.drop(columns='gain').copy()
    draws['gain_draws'] = [np.full(20, g) for g in cells.gain]
    metadata = cells[['cohort', 'outcome', 'horizon_days']].assign(
        **{addons.MATCHED_GROUP: ['yes', 'yes', 'other']})
    _, summary = effect_summaries(cells, draws, metadata, strata=[addons.MATCHED_GROUP])
    pooled = summary.loc[summary.horizon_days.astype(int) == 365]
    matched = pooled.loc[(pooled.stratum == addons.MATCHED_GROUP) & (pooled.stratum_value == 'yes')].iloc[0]
    everything = pooled.loc[pooled.stratum == 'all_cells'].iloc[0]
    assert matched.gain == pytest.approx(.02) and int(matched.n_cells) == 2
    assert everything.gain == pytest.approx(.08) and int(everything.n_cells) == 3


# -- reliability ----------------------------------------------------------------------------

def test_reliability_keeps_specific_model_ids_and_suppresses_small_bins():
    from opera.run.build_paper_plot_tables import reliability_by_model
    rows = []
    for model in ['R_EA', 'J_EA', 'XP', 'X', 'J_L', 'UNCORRECTED_R_EA', 'S_L']:
        for split in ['held_out', 'tuning']:
            for b, n in [(0, 40), (1, 3)]:
                rows.append(dict(model=model, split=split, seed=42, cohort='DLBCL', outcome='overall_survival',
                                 horizon_days=365, probability_bin=b, n=n, w=float(n), predicted_mean=.1,
                                 observed_fraction=.1, predicted_weighted_mean=.1))
    metadata = pd.DataFrame([dict(cohort='DLBCL', outcome='overall_survival', horizon_days=365,
                                  endpoint_group='Death', n_events_train=10, n_patients_train=100)])
    table = reliability_by_model(pd.DataFrame(rows), metadata, addons.RELIABILITY_MODELS, seed=42, min_bin_count=5)
    assert sorted(table.model.unique()) == ['J_EA', 'R_EA', 'X', 'XP']
    assert table.split.eq('held_out').all() and table.n.ge(5).all() and len(table) == 4
    for column in ['model', 'split', 'seed', 'horizon_days', 'n', 'w', 'predicted_weighted_mean', 'observed_fraction']:
        assert column in table
    with pytest.raises(ValueError, match='No reliability bins'):
        reliability_by_model(pd.DataFrame(rows).query("model != 'XP'"), metadata, addons.RELIABILITY_MODELS, seed=42)


# -- FLIPI2 treatment failure ---------------------------------------------------------------

def _exported_recipe():
    """An expanded FLIPI2 entry as the corrected export wrote it (OS-patched, R_EA)."""
    from opera.run.finish_story_inputs import flipi2_os_config
    release = yaml.safe_load(addons.RELEASE_RECIPE.read_text())
    entry = {**release['all_indices']['template'], **release['all_indices']['overrides']['FLIPI2'],
             **release['native_endpoints']['FLIPI2'], 'id': 'flipi2_all_subtypes_native', 'score_label': 'FLIPI2',
             'index_column': 'index', 'index_values': ['FLIPI2'], 'cohorts': ['FL', 'DLBCL'],
             'endpoint_role': 'native', 'model': 'R_EA', 'horizon_days': 365}
    original = copy.deepcopy(entry)
    other = {**copy.deepcopy(entry), 'id': 'ips_all_subtypes_native', 'score_label': 'IPS', 'index_values': ['IPS']}
    exported = flipi2_os_config({'scores': [entry, other]})
    return release, exported, original


def test_treatment_failure_spec_undoes_only_the_os_patch():
    release, exported, original = _exported_recipe()
    spec = addons.treatment_failure_spec(exported, release)
    assert spec == original
    assert spec['outcome'] == 'treatment_failure' and spec['horizon_days'] == 365
    assert spec['endpoint_match'] == 'proxy' and spec['cohorts'] == ['FL', 'DLBCL']
    assert set(addons.os_patch_keys()) >= {'outcome', 'horizon_days', 'horizons_days', 'outcome_label'}


def test_treatment_failure_spec_refuses_unpatched_or_ambiguous_recipes():
    release, exported, original = _exported_recipe()
    with pytest.raises(ValueError, match='OS-patched'):
        addons.treatment_failure_spec({'scores': [original]}, release)
    doubled = copy.deepcopy(exported)
    doubled['scores'].append(copy.deepcopy(doubled['scores'][0]))
    with pytest.raises(ValueError, match='exactly one FLIPI2'):
        addons.treatment_failure_spec(doubled, release)
    wrong_model = copy.deepcopy(exported)
    wrong_model['scores'][0]['model'] = 'J_EA'
    with pytest.raises(ValueError, match='R_EA'):
        addons.treatment_failure_spec(wrong_model, release)


def test_original_recipe_comparison(tmp_path):
    release, exported, original = _exported_recipe()
    spec = addons.treatment_failure_spec(exported, release)
    assert addons.compare_original(spec, tmp_path/'absent.yaml')['status'] == 'original_recipe_absent'
    (tmp_path/'same.yaml').write_text(yaml.safe_dump({'scores': [original]}))
    report = addons.compare_original(spec, tmp_path/'same.yaml')
    assert report['status'] == 'matches' and 'cohorts' in report['compared'] and 'outcome' in report['compared']
    (tmp_path/'template.yaml').write_text(yaml.safe_dump(release))
    assert addons.compare_original(spec, tmp_path/'template.yaml')['status'] == 'matches'
    reworded = {**copy.deepcopy(original), 'endpoint_proxy_note': 'older wording'}
    (tmp_path/'reworded.yaml').write_text(yaml.safe_dump({'scores': [reworded]}))
    report = addons.compare_original(spec, tmp_path/'reworded.yaml')
    assert report['status'] == 'matches_except_wording' and report['wording_differences'] == ['endpoint_proxy_note']
    changed = {**copy.deepcopy(original), 'cohorts': ['FL']}
    (tmp_path/'changed.yaml').write_text(yaml.safe_dump({'scores': [changed]}))
    with pytest.raises(ValueError, match='cohorts'):
        addons.compare_original(spec, tmp_path/'changed.yaml')


def test_reproduction_check_against_reported_flipi2_values():
    row = dict(status='estimated', n_patients=293, n_cases=136, n_controls=76.0,
               index_auc=0.4388596325341239, model_auc=.5)
    assert addons.reproduction_check(row)['passed']
    assert not addons.reproduction_check({**row, 'n_cases': 135})['passed']
    assert not addons.reproduction_check({**row, 'index_auc': .45})['passed']
    assert not addons.reproduction_check({**row, 'status': 'insufficient_cases_controls'})['passed']


def test_prepare_contrasts_writes_registered_style_analysis(tmp_path):
    core, ext = _recipes(tmp_path)
    root = tmp_path/'root'
    for name in ('core_damage', 'paper_registered_01', 'paper_registered_00'):
        (root/'analyses'/name/'results').mkdir(parents=True)
    pd.DataFrame(dict(cohort=['DLBCL', 'DLBCL', 'FL'], outcome='os', horizon_days=[30, 365, 30],
                      n_events_train=[5, 9, 3])).to_csv(tmp_path/'cells.csv', index=False)
    (tmp_path/'manifest.yaml').write_text(yaml.safe_dump({'gain': {'auc': 'candidate_minus_reference'},
                                                         'essential_contrasts': {'tabular': {'T3': 'gain(S_L,X)'}}}))
    ext.update(cell_metadata=str(tmp_path/'cells.csv'), contrast_manifest=str(tmp_path/'manifest.yaml'))
    (root/'analyses/core_damage/analysis.yaml').write_text(yaml.safe_dump(core))
    (root/'analyses/paper_registered_01/analysis.yaml').write_text(yaml.safe_dump(ext))
    (root/'analyses/paper_registered_00/analysis.yaml').write_text(yaml.safe_dump(
        dict(artifacts=[a for a in ext['artifacts'] if a['model'] == 'S_L'])))
    cells = [('DLBCL', 'os', 30), ('DLBCL', 'os', 365)]
    _estimates(root/'analyses/paper_registered_01/results/estimates.csv', cells, cells)
    report = addons.prepare_contrasts(root)
    directory = root/'analyses'/addons.NAME
    config = yaml.safe_load((directory/'analysis.yaml').read_text())
    manifest = yaml.safe_load((directory/'contrasts.yaml').read_text())
    assert manifest['essential_contrasts'] == {addons.NAME: addons.CONTRASTS}
    assert manifest['gain'] == {'auc': 'candidate_minus_reference'}
    assert report['artifacts_per_model'] == {'S_L': 2, 'R_EA': 1, 'LR': 1}
    assert report['matched_cell_group']['cells'] == 2
    flagged = pd.read_csv(config['cell_metadata'])
    assert flagged[addons.MATCHED_COLUMN].tolist() == ['yes', 'yes', 'no']
    assert addons.prepare_contrasts(root) == report  # restartable, identical inputs
    (root/'analyses/paper_registered_00/analysis.yaml').write_text(yaml.safe_dump(
        dict(artifacts=[_artifact(tmp_path, 'S_L', name='other')])))
    with pytest.raises(ValueError, match='different corrected S_L'):
        addons.prepare_contrasts(root)


def test_package_contains_only_named_aggregates(tmp_path):
    import json
    from zipfile import ZipFile
    root = tmp_path
    results = root/'analyses'/addons.NAME/'results'
    results.mkdir(parents=True)
    (results/'analysis_manifest.json').write_text('{}')
    (results/'effect_summaries.csv').write_text('split,seed,contrast,metric,gain\nheld_out,42,CORRECTED_R_EA_VS_LR,auc,0.05\n')
    (results/'contrasts_all_horizons.csv').write_text('split,contrast,gain\nheld_out,CORRECTED_R_EA_VS_LR,0.05\n')
    (results/'patient_gains_INTERNAL.csv').write_text('subject_id,gain\n1,0\n')
    (root/'analyses'/addons.NAME/'preparation.yaml').write_text('status: ready\n')
    reliability = root/'exports'/addons.NAME/'reliability'
    reliability.mkdir(parents=True)
    pd.DataFrame(dict(model=['R_EA'], n=[40])).to_csv(reliability/'calibration.csv.gz', index=False)
    (reliability/'manifest.json').write_text(json.dumps({'status': 'complete'}))
    package = addons.package(root)
    assert package['status'] == 'complete_with_gaps' and package['missing'] == ['flipi2_treatment_failure']
    with ZipFile(root/f'download_{addons.NAME}.zip') as archive:
        names = set(archive.namelist())
    assert f'{addons.NAME}/effect_summaries.csv' in names
    assert f'{addons.NAME}/reliability/calibration.csv.gz' in names
    assert not any('INTERNAL' in n for n in names)
