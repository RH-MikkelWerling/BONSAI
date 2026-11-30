import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from opera.run import ipcw_training_check as m
from opera.run.finish_figure_inputs import sha
from opera.run.prepare_paper_run_bundle import write_bundle
from opera.run.run_paper_queue import file_hash

OUTCOMES = ('neutropenia', 'death')
HORIZONS = (30, 365)
FINES = ('DLBCL', 'FL')


def prepare_main(root):
    """Synthetic corrected queue: J_EA and the horizon-BCE R_EA (epoch-10 encoder)."""
    entries = []
    for model in ('J_EA', 'R_EA'):
        opera = model == 'R_EA'
        config = dict(seed=42, supervision_factorial=dict(regime='J'), model=dict(freeze_encoder=False),
            training=dict(learning_rate=.0005, encoder_lr_multiplier=.05, epochs=30,
                          eval_monitor_metric='val/cr_horizon_bce_endpoint_group_macro'),
            paths=dict(vocabulary='/adapted/vocab.pt'),
            competing_risk=dict(objective='horizon_bce', interval_boundaries_days=[30, 60, 90, 180, 365, 730],
                                readout_mode='outcome_attention' if opera else 'shared',
                                attention_own_corrections=opera, attention_own_rank=8),
            dapt_ckpt=str(root/'adapted/pretraining/version_0/epoch_010.ckpt'),
            cutoff_recovery=dict(exclusive_cutoff='2022-01-01', expected_epochs=10, export_embeddings=True))
        entries.append(dict(name=model, origin='EA', phase='supervision', seed=42, condition={},
                            config=config, recovery_models=[model]))
    bundle = root/'bundles/registered'
    manifest = write_bundle(entries, bundle, provenance={})
    jobs = {row['name']: dict(row=row, models=[row['name']], family='adapted', pretraining_epochs=10,
                              priority=0, splits=['held_out', 'tuning'], removal_splits=[])
            for row in manifest['runs']}
    plan = dict(bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'), jobs=jobs)
    (root/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    return plan


def xp_root(root):
    """Synthetic registered pooled XGBoost fits with predictions for two diseases."""
    tabular = root/'tabular_runs'
    features = root/'features/all__sequence_matched.parquet'
    features.parent.mkdir(parents=True)
    pd.DataFrame({'subject_id': [str(i) for i in range(8)], 'f': range(8)}).to_parquet(features)
    for outcome in OUTCOMES:
        for horizon in HORIZONS:
            job = dict(seed=42, cohort='pooled', cohorts=list(FINES), outcome=outcome, horizon_days=horizon,
                       population=str(root/'population.csv'), outcome_path=str(root/f'{outcome}.parquet'),
                       competing_path=None, eligibility=None, registry_start_date=None,
                       n_hours_start_include=1, pooled=True, source_config_sha256=['a', 'b'],
                       relative_dir=f'seed42/pooled/{outcome}/{horizon}d')
            directory = tabular/job['relative_dir']
            directory.mkdir(parents=True)
            for name in ('xgboost_predictions.csv', 'xgboost_tuning_predictions.csv'):
                pd.DataFrame({'subject_id': [str(i) for i in range(8)],
                              'probability': [0.1 + 0.01*i + horizon/1e4 for i in range(8)]}).to_csv(
                                  directory/name, index=False)
            (directory/'xgboost_metadata.json').write_text(json.dumps(dict(features=str(features))))
            (directory/'training_complete.json').write_text(json.dumps(dict(inputs=dict(
                job=job, training_code_sha256='registered', feature_sha256=file_hash(features),
                input_sha256={'population': 'p'}), outputs={})))
    return tabular


def test_preparation_clones_r_ea_and_every_xp_fit_changing_only_the_weighting(tmp_path):
    plan = prepare_main(tmp_path)
    tabular = xp_root(tmp_path)
    frozen = (tmp_path/'queue_plan.yaml').read_bytes()
    receipt = m.prepare(tmp_path, tabular)
    assert receipt['scope'] == 'Exploratory IPCW-training sensitivity check; no primary alias changes'
    assert receipt['model'] == 'R_EA_IPCW' and receipt['tabular_model'] == 'XP_IPCW'
    assert receipt['reference_job'] == 'R_EA' and receipt['tabular_fits'] == 4
    base, job, path, config = m.fit_details(receipt)
    assert base == tmp_path/'ipcw_training_check'
    source = m.read(Path(plan['bundle'])/plan['jobs']['R_EA']['row']['config_path'])
    assert m.changed_keys(source, config) == {('competing_risk', 'censoring_weights')}
    assert config['competing_risk']['censoring_weights'] == 'ipcw'
    assert config['dapt_ckpt'] == source['dapt_ckpt'] and config['seed'] == 42
    assert config['training'] == source['training']  # epochs, LR, selection metric unchanged
    assert job['models'] == ['R_EA_IPCW'] and job['splits'] == ['held_out', 'tuning']
    plan_tabular = m.tabular_plan(receipt)
    assert sorted(s['job']['relative_dir'] for s in plan_tabular['jobs']) == sorted(
        f'seed42/pooled/{o}/{h}d' for o in OUTCOMES for h in HORIZONS)
    assert m.prepare(tmp_path, tabular) == receipt
    assert (tmp_path/'queue_plan.yaml').read_bytes() == frozen
    assert m.read(Path(plan['bundle'])/plan['jobs']['R_EA']['row']['config_path']) == source


def test_recipe_requires_registered_horizon_bce_without_weights():
    with pytest.raises(ValueError, match='seed-42'):
        m.ipcw_recipe(dict(seed=1, competing_risk=dict(objective='horizon_bce')))
    with pytest.raises(ValueError, match='horizon_bce'):
        m.ipcw_recipe(dict(seed=42, competing_risk=dict(objective='piecewise_exponential')))
    with pytest.raises(ValueError, match='already sets'):
        m.ipcw_recipe(dict(seed=42, competing_risk=dict(objective='horizon_bce', censoring_weights='ipcw')))


def test_changed_add_on_or_feature_matrix_is_refused(tmp_path):
    prepare_main(tmp_path)
    tabular = xp_root(tmp_path)
    receipt = m.prepare(tmp_path, tabular)
    _, job, _, config = m.fit_details(receipt)
    config_file = tmp_path/'ipcw_training_check/bundles/ipcw'/job['row']['config_path']
    edited = copy.deepcopy(config)
    edited['competing_risk']['censoring_weights'] = 'none'
    config_file.write_text('# @package _global_\n' + yaml.safe_dump(edited, sort_keys=False))
    with pytest.raises(ValueError):
        m.prepare(tmp_path, tabular)
    pd.DataFrame({'subject_id': ['x']}).to_parquet(tmp_path/'features/all__sequence_matched.parquet')
    with pytest.raises(ValueError, match='feature matrix changed'):
        m.xp_jobs(tabular)


def test_tabular_command_is_the_registered_xp_command_through_the_ipcw_wrapper(tmp_path):
    from types import SimpleNamespace
    from opera.run.paper_tabular_queue import training_command
    prepare_main(tmp_path)
    tabular = xp_root(tmp_path)
    receipt = m.prepare(tmp_path, tabular)
    spec = m.tabular_plan(receipt)['jobs'][0]
    output = tmp_path/'out'
    command = m.tabular_command(spec, output)
    registered = training_command(spec['job'], SimpleNamespace(
        features_dir=tmp_path/'features', feature_profile='sequence_matched', output_dir=tabular))
    differences = [(a, b) for a, b in zip(command, registered) if a != b]
    assert differences == [('opera.run.train_tabular_ipcw', 'opera.run.train_tabular_baselines'),
                           (str(output), str(tabular/spec['job']['relative_dir']))]
    assert command[len(registered):] == ['--censoring_group_col', 'cohort_fine']
    for flag in ('--known_status_cif', '--tune'):
        assert flag in command
    assert command[command.index('--models') + 1] == 'xgboost'
    assert command[command.index('--selection_metric') + 1] == 'log_loss'


def test_tabular_fit_records_receipts_and_refuses_changed_inputs(tmp_path, monkeypatch):
    prepare_main(tmp_path)
    receipt = m.prepare(tmp_path, xp_root(tmp_path))
    base = Path(receipt['queue_root'])
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index('--output_dir') + 1])
        for name in m.TABULAR_OUTPUTS:
            (output/name).write_text('subject_id,probability\n')
        return type('Result', (), {'returncode': 0})()
    monkeypatch.setattr(m.subprocess, 'run', execute)
    states = m.fit_tabular(tmp_path)
    assert set(states.values()) == {'fitted'} and len(calls) == 4
    assert m.fit_tabular(tmp_path) == states and len(calls) == 4  # reused
    assert m.status(tmp_path)['tabular'] == {'fitted': 4}
    spec = m.tabular_plan(receipt)['jobs'][0]
    changed = copy.deepcopy(spec)
    changed['feature_sha256'] = 'other'
    with pytest.raises(ValueError, match='inputs changed'):
        m.fit_tabular_one(base, changed, 'cohort_fine')


def _registered_table(cell, probabilities, absent=()):
    return pd.DataFrame({'subject_id': [str(s) for s in probabilities], 'time_days': 400.0, 'event': 0,
                         'probability': list(probabilities.values()),
                         'prediction_absent_zero_weight': [s in absent for s in probabilities],
                         **cell})


def test_swap_keeps_registered_rows_and_requires_identical_patients():
    cell = dict(cohort='FL', outcome='death', horizon_days=30, split='held_out')
    registered = _registered_table(cell, {'1': 0.2, '2': 0.0, '3': 0.4}, absent={'2'})
    ipcw = pd.Series({'1': 0.25, '3': 0.45, '9': 0.9})  # '9' is another disease
    table = m.swap_probabilities(registered, ipcw)
    assert table.probability.tolist() == [0.25, 0.0, 0.45]
    assert table.drop(columns='probability').equals(registered.drop(columns='probability'))
    with pytest.raises(ValueError, match='different patients'):
        m.swap_probabilities(registered, pd.Series({'1': 0.25}))


def test_analysis_pairs_both_refits_with_registered_predictions(tmp_path, monkeypatch):
    plan = prepare_main(tmp_path)
    tabular = xp_root(tmp_path)
    manifest = tmp_path/'contrasts.yaml'
    manifest.write_text(yaml.safe_dump(dict(essential_contrasts=dict(main={'OLD': 'gain(R_EA,J_EA)'}))))
    source = tmp_path/'source.yaml'
    source.write_text(yaml.safe_dump(dict(contrast_manifest=str(manifest), cell_metadata='/frozen/cells.csv',
                                          bootstrap=dict(replicates=2000))))
    artifacts = [dict(model=model, split=split, seed=42, path=f'/{model}/{split}/predictions.parquet')
                 for model in ('J_EA', 'X', 'R_EA') for split in ('tuning', 'held_out')]
    xp_dir = tmp_path/'registered_xp'
    xp_dir.mkdir()
    for outcome in OUTCOMES:
        for horizon in HORIZONS:
            for split in ('tuning', 'held_out'):
                # As paper_analysis_inventory builds them: read from the fit's CSV.
                name = 'xgboost_tuning_predictions.csv' if split == 'tuning' else 'xgboost_predictions.csv'
                fitted = pd.read_csv(tabular/f'seed42/pooled/{outcome}/{horizon}d'/name)
                for fine, ids in zip(FINES, ((0, 1, 2, 3), (4, 5, 6, 7))):
                    probs = {i: fitted.probability[i] for i in ids}
                    path = xp_dir/f'{outcome}_{horizon}_{fine}_{split}.parquet'
                    _registered_table(dict(cohort=fine, outcome=outcome, horizon_days=horizon, split=split),
                                      probs).to_parquet(path)
                    artifacts.append(dict(model='XP', split=split, seed=42, path=str(path), format='long',
                                          data_contract='paper'))
    inventory = tmp_path/'registered.yaml'
    inventory.write_text(yaml.safe_dump([dict(source=str(source), artifacts=[dict(artifact=a) for a in artifacts])]))
    plan.update(analyses=str(inventory), analyses_sha256=m.sha(inventory))
    (tmp_path/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    # Auto-detection of the registered XP root by matching its predictions.
    assert m.lineage_matches(tabular, m.xp_declarations(plan))
    receipt = m.prepare(tmp_path, tabular)
    monkeypatch.setattr(m, 'completed', lambda *a: False)
    assert m.prepare_analysis(tmp_path)['status'] == 'waiting'
    monkeypatch.setattr(m, 'completed', lambda *a: True)
    from opera.run import cutoff_recovery_results as results
    captured = []

    def rebound(root, plan, declarations):
        captured.extend(d['artifact']['model'] for d in declarations)
        return copy.deepcopy([d['artifact'] for d in declarations]), set(), [], []
    monkeypatch.setattr(results, 'rebound_artifacts', rebound)
    base, job, _, _ = m.fit_details(receipt)
    for split in ('tuning', 'held_out'):
        target = base/'predictions'/job['row']['run_directory']/split/'direct_cr_predictions.parquet'
        target.parent.mkdir(parents=True)
        target.write_text('')
    assert m.prepare_analysis(tmp_path)['status'] == 'waiting'  # XP_IPCW fits pending
    for spec in m.tabular_plan(receipt)['jobs']:
        output = m.tabular_directory(base, spec)
        output.mkdir(parents=True)
        for name in ('xgboost_predictions.csv', 'xgboost_tuning_predictions.csv'):
            pd.DataFrame({'subject_id': [str(i) for i in range(8)], 'probability': 0.5}).to_csv(output/name, index=False)
        (output/'training_complete.json').write_text('{}')
    report = m.prepare_analysis(tmp_path)
    assert report['status'] == 'ready' and report['n_tabular_cells'] == 16
    assert set(captured) == {'R_EA', 'XP'}
    config = m.read(report['analysis'])
    assert config['bootstrap'] == dict(replicates=2000) and config['cell_metadata'] == '/frozen/cells.csv'
    contrasts = m.read(config['contrast_manifest'])['essential_contrasts']
    assert contrasts == {'ipcw_training_check': {
        'IPCW_MINUS_R_EA': 'gain(R_EA_IPCW,R_EA)', 'IPCW_MINUS_XP': 'gain(XP_IPCW,XP)',
        'R_EA_VS_XP': 'gain(R_EA,XP)', 'R_EA_IPCW_VS_XP_IPCW': 'gain(R_EA_IPCW,XP_IPCW)'}}
    neural = [a for a in config['artifacts'] if a['model'] == 'R_EA_IPCW']
    assert sorted(a['split'] for a in neural) == ['held_out', 'tuning']
    tabular_rows = [a for a in config['artifacts'] if a['model'] == 'XP_IPCW']
    assert len(tabular_rows) == 16 and all(a['data_contract'] == 'paper' for a in tabular_rows)
    table = pd.read_parquet(tabular_rows[0]['path'])
    assert (table.probability == 0.5).all() and set(table.cohort) <= set(FINES)
    assert config['contrast_touch_models'] == ['R_EA_IPCW', 'XP_IPCW']


def test_lineage_check_rejects_a_different_tabular_root(tmp_path):
    tabular = xp_root(tmp_path)
    cell = dict(cohort='FL', outcome='death', horizon_days=30, split='held_out')
    path = tmp_path/'other.parquet'
    _registered_table(cell, {'4': 0.99}).to_parquet(path)
    assert not m.lineage_matches(tabular, [dict(path=str(path))])


def test_package_refuses_before_results(tmp_path):
    prepare_main(tmp_path)
    m.prepare(tmp_path, xp_root(tmp_path))
    with pytest.raises(ValueError, match='analysis not complete'):
        m.package(tmp_path)


def test_calibration_summary_by_horizon_is_paired_over_common_cells(tmp_path):
    rows = []
    for model, slope in (('R_EA', 1.0), ('R_EA_IPCW', 0.9), ('XP', 1.1), ('XP_IPCW', 1.0)):
        for cohort in FINES:
            for horizon in HORIZONS:
                rows.append(dict(model=model, split='held_out', seed=42, cohort=cohort, outcome='death',
                                 horizon_days=horizon, status='estimated', calibration_slope=slope,
                                 observed_expected_ratio=1.0, calibration_in_the_large=0.0))
    rows.append(dict(model='R_EA_IPCW', split='held_out', seed=42, cohort='X', outcome='death', horizon_days=30,
                     status='too_few_events'))
    pd.DataFrame(rows).to_csv(tmp_path/'calibration_summary.csv', index=False)
    table = m.calibration_by_horizon(tmp_path)
    assert set(table.comparison) == {'R_EA_IPCW_vs_R_EA', 'XP_IPCW_vs_XP'}
    neural = table[table.comparison.eq('R_EA_IPCW_vs_R_EA')]
    assert neural.n_cells.tolist() == [2, 2]
    assert neural.median_paired_difference_calibration_slope.tolist() == pytest.approx([-0.1, -0.1])
    assert 'subject_id' not in table
