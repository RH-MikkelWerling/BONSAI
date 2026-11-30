import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from opera.run.prepare_paper_run_bundle import write_bundle
from opera.run.prepare_cutoff_recovery_queue import prepare
from opera.run.cutoff_recovery_worker import completed, fingerprint
from opera.run.cutoff_recovery_results import prepare_analysis, rebound_artifacts, package


def test_final_export_preflight_requires_existing_national_embeddings(tmp_path):
    from opera.run.prepare_cutoff_recovery_queue import export_source_blockers
    declarations = []
    for model in ('J_L', 'J_OA_OWN_L', 'J_EA', 'R_EA', 'R_AB_EA', 'J_E', 'R_E'):
        for split in ('tuning', 'held_out'):
            directory = tmp_path/model/split
            directory.mkdir(parents=True)
            declarations.append(dict(action='reuse' if model in {'J_E', 'R_E'} else 'replace',
                artifact=dict(model=model, split=split, seed=42, path=str(directory/'direct_cr_predictions.parquet'))))
    analyses = [dict(artifacts=declarations)]
    assert len(export_source_blockers(analyses)) == 4
    for model in ('J_E', 'R_E'):
        for split in ('tuning', 'held_out'):
            directory = tmp_path/model/split
            (directory/'patient_embeddings.npz').write_bytes(b'present')
            (directory/'patient_embeddings.metadata.json').write_text('{}')
            (directory/'evaluation_complete.json').write_text(json.dumps(dict(inputs=dict(export_embeddings=True))))
    assert export_source_blockers(analyses) == []
    assert len(export_source_blockers([dict(artifacts=declarations[:-1])])) == 1


def test_export_archive_readiness_rejects_interrupted_zip(tmp_path):
    from zipfile import ZipFile
    from opera.run.cutoff_recovery_exports import archive_ready
    path = tmp_path/'download.zip'
    assert not archive_ready(path)
    path.write_bytes(b'PK interrupted writer')
    assert not archive_ready(path)
    with ZipFile(path, 'w') as archive:
        archive.writestr('summary.csv', 'model,gain\nJ_EA,0.01\n')
    assert archive_ready(path)
    path.write_bytes(path.read_bytes()[:-8])
    assert not archive_ready(path)


def test_results_marks_overall_complete_only_after_required_exports(tmp_path, monkeypatch):
    from opera.run import cutoff_recovery_results as results
    from opera.run.finish_figure_inputs import sha
    sources = tmp_path/'sources.yaml'
    sources.write_text('[]\n')
    (tmp_path/'queue_plan.yaml').write_text(yaml.safe_dump(dict(analyses=str(sources), analyses_sha256=sha(sources))))
    monkeypatch.setattr(results, 'prepare_core', lambda *a: dict(status='ready'))
    monkeypatch.setattr(results, 'run_analysis', lambda *a: None)
    publications = []
    monkeypatch.setattr(results, 'package', lambda root: publications.append(read(root/'pipeline_status.json')))
    monkeypatch.setattr(results.subprocess, 'run', lambda *a, **k: None)
    output = tmp_path/'final_interpretation'
    output.mkdir()
    (output/'interpretation_manifest.json').write_text('{"status":"complete"}')
    results.watch(tmp_path, execute=True, exports=True, wait_interpretation=True)
    assert publications[-1]['overall']['status'] == 'complete'
    assert publications[-1]['exports']['status'] == 'complete'
    assert publications[-1]['interpretation']['status'] == 'complete'


def source_bundle(tmp_path, configs):
    bundle = tmp_path/'source_bundle'
    entries = [dict(name=name, phase='supervision', origin='L', seed=42, condition={}, config=cfg)
               for name, cfg in configs.items()]
    report = write_bundle(entries, bundle, provenance={})
    return bundle, report


def base_config(tmp_path):
    return dict(dapt_ckpt=str(tmp_path/'pretrain_scaled_time2vec_hidden256/version_0/epoch_010.ckpt'),
                supervision_factorial=dict(regime='J'), seed=42,
                model=dict(freeze_encoder=False), training=dict(learning_rate=.001),
                paths=dict(vocabulary=str(tmp_path/'vocabulary.pt')))


def artifact(tmp_path, row, model, split='held_out', suffix=None):
    directory = tmp_path/'predictions'/row['run_directory']/split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/(suffix or 'direct_cr_predictions.parquet')
    path.write_bytes(b'original predictions')
    (directory/'evaluation_complete.json').write_text(json.dumps(dict(inputs=dict(config_sha256=row['config_sha256']))))
    return dict(path=str(path), model=model, split=split, seed=42, format='direct_cif', data_contract='frozen')


def analysis_source(tmp_path, artifacts):
    manifest = tmp_path/'contrasts.yaml'
    manifest.write_text(yaml.safe_dump(dict(essential_contrasts=dict(main=dict(P5='gain(J_L,XP)')))))
    path = tmp_path/'analysis.yaml'
    path.write_text(yaml.safe_dump(dict(artifacts=artifacts, contrast_manifest=str(manifest),
                                      opera_model=None, bootstrap_replicates=1000, bootstrap_seed=2026)))
    return path


def read(path):
    return yaml.safe_load(Path(path).read_text())


def test_queue_contains_only_registered_affected_fits_and_reuses_random_tabular(tmp_path, monkeypatch):
    cfg = base_config(tmp_path)
    random = dict(copy.deepcopy(cfg), encoder_initialization='random')
    unused = copy.deepcopy(cfg); unused['training']['learning_rate'] = .002
    bundle, report = source_bundle(tmp_path, {'joint': cfg, 'random': random, 'old_search': unused})
    rows = {r['name']: r for r in report['runs']}
    artifacts = [artifact(tmp_path, rows['joint'], 'J_L', split) for split in ('tuning', 'held_out')]
    artifacts.append(artifact(tmp_path, rows['random'], 'J_RI'))
    xp = tmp_path/'xgboost.parquet'; xp.write_bytes(b'unchanged')
    artifacts.append(dict(path=str(xp), model='XP', split='held_out', seed=42, data_contract='frozen'))
    source = analysis_source(tmp_path, artifacts)
    monkeypatch.setattr('opera.run.prepare_cutoff_recovery_queue.verify_affected_checkpoint', lambda *a: None)
    root = tmp_path/'recovery'
    result = prepare(tmp_path, root, [source], [bundle])
    assert result['affected_fits'] == 1
    assert result['reused_models'] == ['J_RI', 'XP']
    plan = read(root/'queue_plan.yaml')
    job, = plan['jobs'].values()
    assert job['models'] == ['J_L'] and job['priority'] == 0
    assert job['splits'] == ['held_out', 'tuning']
    new = read(Path(plan['bundle'])/job['row']['config_path'])
    assert new['training'] == cfg['training']
    assert new['dapt_ckpt'].startswith(str(root))
    assert prepare(tmp_path, root, [source], [bundle]) == result
    assert read(source)['artifacts'] == artifacts


def test_supervised_predecessor_is_remapped_and_trained_once_without_unneeded_exports(tmp_path, monkeypatch):
    cfg = base_config(tmp_path)
    # Obtain the predecessor's stable scientific run directory first.
    first, first_report = source_bundle(tmp_path, {'joint': cfg})
    parent = first_report['runs'][0]
    child = copy.deepcopy(cfg)
    child['source_opera_ckpt'] = str(tmp_path/'old_runs'/parent['run_directory']/'best.ckpt')
    child['model']['freeze_encoder'] = True
    child_bundle = tmp_path/'child_bundle'
    child_report = write_bundle([dict(name='frozen_head', phase='pretraining_control', origin='FZ', seed=42,
                                     condition={}, config=child)], child_bundle, provenance={})
    source = analysis_source(tmp_path, [artifact(tmp_path, child_report['runs'][0], 'J_FZ')])
    monkeypatch.setattr('opera.run.prepare_cutoff_recovery_queue.verify_affected_checkpoint', lambda *a: None)
    root = tmp_path/'recovery'
    result = prepare(tmp_path, root, [source], [first, child_bundle])
    assert result['affected_fits'] == 2
    plan = read(root/'queue_plan.yaml')
    frozen, = [j for j in plan['jobs'].values() if j['models'] == ['J_FZ']]
    dependency, = frozen['dependencies']
    parent_job = plan['jobs'][dependency]
    assert parent_job['models'] == [] and parent_job['splits'] == []
    cloned = read(Path(plan['bundle'])/frozen['row']['config_path'])
    assert cloned['source_opera_ckpt'] == str(root/'neural_runs'/parent_job['row']['run_directory']/'best.ckpt')


def test_unbound_artifact_blocks_publication_instead_of_reusing_old_fit(tmp_path):
    source = analysis_source(tmp_path, [dict(model='J_L', path=str(tmp_path/'unknown.parquet'), split='held_out')])
    root = tmp_path/'recovery'
    with pytest.raises(ValueError, match='unresolved artifact'):
        prepare(tmp_path, root, [source], [])
    assert (root/'preparation_blockers.json').is_file()
    assert not (root/'queue_plan.yaml').exists()


def test_restart_receipt_detects_changed_outputs(tmp_path):
    (tmp_path/'completed').mkdir()
    artifact_file = tmp_path/'forecast'; artifact_file.write_bytes(b'original')
    marker = dict(config_sha256='frozen', files=[fingerprint(artifact_file)])
    (tmp_path/'completed/job.json').write_text(json.dumps(marker))
    job = dict(row=dict(config_sha256='frozen'))
    assert completed(tmp_path, 'job', job)
    artifact_file.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        completed(tmp_path, 'job', job)


def test_rebound_analysis_preserves_rules_and_requires_new_evaluations(tmp_path):
    root = tmp_path/'recovery'; root.mkdir()
    original = tmp_path/'old.parquet'; original.write_bytes(b'old')
    declaration = dict(artifact=dict(model='J_L', path=str(original), split='held_out', data_contract='frozen'),
                       action='replace', job='joint')
    job = dict(row=dict(run_directory='L/seed42/new', config_sha256='newcfg'))
    plan = dict(jobs=dict(joint=job))
    records, _, waiting, _ = rebound_artifacts(root, plan, [declaration])
    assert waiting == ['joint'] and not records
    directory = root/'predictions/L/seed42/new/held_out'; directory.mkdir(parents=True)
    forecast = directory/'direct_cr_predictions.parquet'; forecast.write_bytes(b'new')
    (root/'completed').mkdir()
    (root/'completed/joint.json').write_text(json.dumps(dict(status='evaluated', config_sha256='newcfg', files=[fingerprint(forecast)])))
    source = analysis_source(tmp_path, [declaration['artifact']])
    from opera.run.finish_figure_inputs import sha
    report = prepare_analysis(root, plan, dict(source=str(source), source_sha256=sha(source), artifacts=[declaration]), 'test')
    new = read(report['analysis'])
    assert new['bootstrap_replicates'] == 1000 and new['bootstrap_seed'] == 2026
    assert new['artifacts'][0]['path'] == str(forecast)
    assert new['contrast_touch_models'] == ['J_L']
    assert original.read_bytes() == b'old'


def test_download_excludes_raw_predictions_and_refuses_patient_tables(tmp_path):
    root = tmp_path/'recovery'; results = root/'analyses/core_damage/results'; results.mkdir(parents=True)
    (results/'analysis_manifest.json').write_text('{}')
    (results/'effect_summaries.csv').write_text('contrast,gain\nnew_vs_old,0.01\n')
    (results/'predictions_INTERNAL.parquet').write_bytes(b'patients')
    package(root)
    from zipfile import ZipFile
    with ZipFile(root/'download_cutoff_recovery.zip') as archive:
        assert archive.namelist() == ['core_damage/effect_summaries.csv']
    (results/'effect_summaries.csv').write_text('subject_id,gain\n123,0.01\n')
    with pytest.raises(ValueError, match='Patient column'):
        package(root)


def test_source_model_alias_is_explicit_and_does_not_modify_original_forecast(tmp_path):
    from opera.run.analyse_locked_predictions import read_artifact
    path = tmp_path/'original.parquet'
    frame = pd.DataFrame(dict(subject_id=['a', 'b'], cohort=['DLBCL']*2, outcome=['event']*2,
        model=['J_L']*2, split=['held_out']*2, time_days=[400., 20.], event=[0, 1], cif_365d=[.1, .8]))
    frame.to_parquet(path, index=False)
    loaded, _ = read_artifact(dict(path=str(path), format='direct_cif', model='J_L',
                                  model_alias='UNCORRECTED_J_L', seed=42, data_contract='frozen'))
    assert set(loaded.model) == {'UNCORRECTED_J_L'}
    assert set(pd.read_parquet(path).model) == {'J_L'}


def test_worker_claims_main_fit_before_specialist_even_if_listed_later(tmp_path, monkeypatch):
    from opera.run import cutoff_recovery_worker as worker
    from opera.run.finish_figure_inputs import sha
    root = tmp_path/'recovery'; bundle = root/'bundle'; bundle.mkdir(parents=True)
    (bundle/'bundle.json').write_text('{}')
    jobs = {}
    for name, priority in [('specialist', 20), ('main', 0)]:
        (bundle/f'{name}.yaml').write_text('{}')
        jobs[name] = dict(priority=priority, models=[name], row=dict(seed=42,
            config_path=f'{name}.yaml', config_sha256=name, run_directory=f'L/seed42/{name}'))
    (root/'queue_plan.yaml').write_text(yaml.safe_dump(dict(bundle=str(bundle),
        bundle_sha256=sha(bundle/'bundle.json'), jobs=jobs)))
    monkeypatch.setattr(worker, 'encoder_ready', lambda cfg: True)
    monkeypatch.setattr('opera.run.paper_worker.record_attempt', lambda *args: None)
    claimed = []
    def child(command, **kwargs):
        digest = command[-1]; claimed.append(digest)
        (root/'completed').mkdir(exist_ok=True)
        (root/'completed'/f'{digest}.json').write_text(json.dumps(dict(config_sha256=digest, files=[])))
    monkeypatch.setattr(worker.subprocess, 'run', child)
    worker.work(root, max_jobs=1)
    assert claimed == ['main']
    assert not (root/'neural_runs/L/seed42/main/.worker_claim.json').exists()


def test_pending_approved_local_fraction_is_included_without_rerunning_old_search(tmp_path, monkeypatch):
    cfg = base_config(tmp_path)
    fraction = copy.deepcopy(cfg); fraction['training']['train_patient_fraction'] = .1
    bundle = tmp_path/'data/paper_256_v3/bundles/current'
    report = write_bundle([
        dict(name='joint', phase='supervision', origin='L', seed=42, condition={}, config=cfg),
        dict(name='fraction', phase='data_efficiency', origin='L', seed=42, condition={}, config=fraction)],
        bundle, provenance={})
    national = tmp_path/'data/paper_256_v3_national_20261111'
    (national/'direct_fits').mkdir(parents=True)
    (national/'direct_fits/bundle.json').write_text(json.dumps(dict(provenance=dict(frozen_local_bundle=str(bundle)))))
    (national/'adapted_fits').mkdir()
    (national/'adapted_fits/bundle.json').write_text(json.dumps(dict(runs=[])))
    source = analysis_source(tmp_path, [artifact(tmp_path, report['runs'][0], 'J_L')])
    monkeypatch.setattr('opera.run.prepare_cutoff_recovery_queue.verify_affected_checkpoint', lambda *a: None)
    root = tmp_path/'recovery'
    result = prepare(tmp_path, root, [source], [bundle])
    assert result['affected_fits'] == 2
    plan = read(root/'queue_plan.yaml')
    models = {model for job in plan['jobs'].values() for model in job['models']}
    assert models == {'J_L', 'J_L_F10'}


def test_clear_stale_handles_interrupted_evaluation_after_training_completed(tmp_path):
    from datetime import datetime, timedelta, timezone
    from opera.run.cutoff_recovery_worker import clear_stale
    root = tmp_path/'recovery'; run = root/'neural_runs/L/seed42/main'; run.mkdir(parents=True)
    (root/'queue_plan.yaml').write_text(yaml.safe_dump(dict(jobs=dict(main=dict(row=dict(run_directory='L/seed42/main'))))))
    (run/'training_complete.json').write_text('{}')
    claim = run/'.worker_claim.json'
    claim.write_text(json.dumps(dict(heartbeat_at=(datetime.now(timezone.utc)-timedelta(hours=2)).isoformat(),
                                     host='stopped-node', worker='old-worker')))
    assert len(clear_stale(root)) == 1
    assert claim.exists()
    with pytest.raises(ValueError, match='Confirm'):
        clear_stale(root, execute=True)
    clear_stale(root, execute=True, confirmed_stopped=True)
    assert not claim.exists() and (run/'training_complete.json').is_file()


def test_only_one_idle_worker_runs_interpretation_and_completed_run_is_reused(tmp_path, monkeypatch):
    from opera.run import cutoff_recovery_worker as worker
    root = tmp_path/'recovery'; root.mkdir()
    monkeypatch.setattr(worker, 'interpretation_ready', lambda *args: True)
    calls = []
    def child(command, **kwargs):
        calls.append(command)
        if 'opera.run.cutoff_recovery_model_exports' in command:
            from opera.run.build_paper_embedding_tables import PROJECTION_VERSION
            directory = root/'exports'/f'model_exports_{PROJECTION_VERSION}'
            directory.mkdir(parents=True)
            (directory/'status.json').write_text(json.dumps(dict(status='complete', projection_version=PROJECTION_VERSION)))
        if 'opera.run.run_final_interpretation' in command:
            directory = root/'final_interpretation'; directory.mkdir()
            (directory/'interpretation_manifest.json').write_text(json.dumps(dict(status='complete')))
    monkeypatch.setattr(worker.subprocess, 'run', child)
    assert worker.try_interpretation(root, {}, 'one') == 'complete'
    assert worker.try_interpretation(root, {}, 'two') == 'complete'
    assert len(calls) == 2
    assert not (root/'interpretation_task/.worker_claim.json').exists()


def test_unaffected_summary_rows_are_reused_without_changing_raw_new_results(tmp_path):
    from opera.run.cutoff_recovery_results import reuse_unaffected_summaries
    source = analysis_source(tmp_path, [])
    original = read(source)
    Path(original['contrast_manifest']).write_text(yaml.safe_dump(dict(essential_contrasts=dict(main=dict(
        T4='gain(X,LR)', P5='gain(J_L,S_L)')))))
    old = tmp_path/'results'; old.mkdir()
    (old/'analysis_manifest.json').write_text('{}')
    pd.DataFrame(dict(contrast=['T4', 'P5'], gain=[.1, .2])).to_csv(old/'effect_summaries.csv', index=False)
    directory = tmp_path/'recovery/analyses/main'; results = directory/'results'; results.mkdir(parents=True)
    new_path = results/'effect_summaries.csv'
    pd.DataFrame(dict(contrast=['P5'], gain=[.15])).to_csv(new_path, index=False)
    raw = new_path.read_bytes()
    destination = reuse_unaffected_summaries(directory, dict(recovery_original_analysis=str(source),
                                                          contrast_touch_models=['J_L', 'S_L']))
    merged = pd.read_csv(destination/'effect_summaries.csv').set_index('contrast')
    assert merged.loc['P5', 'gain'] == .15 and merged.loc['T4', 'gain'] == .1
    assert merged.loc['T4', 'recovery_provenance'] == 'reused_unaffected_original'
    assert new_path.read_bytes() == raw


def test_interpretation_view_names_the_same_corrected_adapted_fit(tmp_path, monkeypatch):
    cfg = base_config(tmp_path)
    cfg['dapt_ckpt'] = str(tmp_path/'external_dapt/version_0/best.ckpt')
    bundle = tmp_path/'source'
    manifest = write_bundle([dict(name='seed42/EA/R', phase='external', origin='EA', seed=42,
                                  condition={}, config=cfg)], bundle, provenance={})
    source = analysis_source(tmp_path, [artifact(tmp_path, manifest['runs'][0], 'R_EA')])
    monkeypatch.setattr('opera.run.prepare_cutoff_recovery_queue.verify_affected_checkpoint', lambda *a: None)
    root = tmp_path/'recovery'
    prepare(tmp_path, root, [source], [bundle])
    view = json.loads((root/'adapted_fits/bundle.json').read_text())
    row, = view['runs']
    assert row['name'] == 'seed42/EA/R'
    plan = read(root/'queue_plan.yaml'); job, = plan['jobs'].values()
    assert set(job['splits']) == {'train', 'tuning', 'held_out'}
    assert row['run_directory'] == job['row']['run_directory']
    assert (root/'adapted_fits'/row['config_path']).read_bytes() == (Path(plan['bundle'])/job['row']['config_path']).read_bytes()


def test_late_model_export_reuses_completed_arrows_and_packages_only_aggregates(tmp_path, monkeypatch):
    from opera.run import cutoff_recovery_model_exports as module
    from opera.run.build_paper_embedding_tables import PROJECTION_VERSION
    root = tmp_path/'recovery'; directory = root/'exports'/f'model_exports_{PROJECTION_VERSION}'; directory.mkdir(parents=True)
    arrows = directory/'correction_arrows'; arrows.mkdir()
    (arrows/'correction_arrows.csv').write_text('outcome,n\nOS,30\n')
    (arrows/'correction_arrow_density.csv').write_text('x,y,n\n0,0,30\n')
    (arrows/'correction_arrows.json').write_text('{}')
    figures = directory/'figures'; figures.mkdir()
    (figures/'figure_manifest.json').write_text('{}')
    private = directory/'private'; private.mkdir()
    monkeypatch.setattr(module, 'final_fit', lambda root: dict(checkpoint=tmp_path/'weights',
                                                             checkpoint_sha256='selected'))
    monkeypatch.setattr(module, 'map_config', lambda *args: (private, tmp_path/'metadata', {'sha':'selected'}, tmp_path/'predictions'))
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **kw: pytest.fail('Completed arrows must not be recalculated'))
    module.run(root)
    from zipfile import ZipFile
    archive = directory/'download_model_exports.zip'
    with ZipFile(archive) as handle:
        assert sorted(handle.namelist()) == ['correction_arrow_density.csv', 'correction_arrows.csv', 'correction_arrows.json']
    previous = archive.read_bytes()
    (arrows/'correction_arrows.csv').write_text('subject_id,n\n123,30\n')
    with pytest.raises(ValueError, match='Patient columns'):
        module.run(root)
    assert archive.read_bytes() == previous


def test_core_damage_recipe_loads_corrected_original_and_reused_predictions_together(tmp_path, monkeypatch):
    from opera.run.cutoff_recovery_results import prepare_core
    from opera.run.analyse_locked_predictions import prepare_analysis_predictions
    root = tmp_path/'recovery'; root.mkdir()
    declarations, jobs = [], {}
    models = ['J_L', 'J_OA_OWN_L', 'J_EA', 'R_EA', 'J_E', 'R_E', 'X', 'XP']
    changed = {'J_L', 'J_OA_OWN_L', 'J_EA', 'R_EA'}
    metadata = pd.DataFrame(dict(subject_id=['t1','t2','h1','h2'], cohort_fine=['DLBCL']*4))
    metadata_path = tmp_path/'metadata.csv'; metadata.to_csv(metadata_path, index=False)
    for model in models:
        for split, ids in [('tuning',['t1','t2']), ('held_out',['h1','h2'])]:
            frame = pd.DataFrame(dict(subject_id=ids, cohort=['DLBCL']*2, outcome=['event']*2,
                                     split=[split]*2, time_days=[400.,20.], event=[0,1], cif_365d=[.2,.7]))
            old = tmp_path/'old'/model/split/'direct_cr_predictions.parquet'; old.parent.mkdir(parents=True)
            frame.to_parquet(old, index=False)
            artifact_spec = dict(path=str(old), model=model, split=split, seed=42, format='direct_cif', data_contract='frozen')
            if model in changed:
                row = dict(run_directory=f'L/seed42/{model}', config_sha256=model)
                jobs[model] = dict(row=row)
                new = root/'predictions'/row['run_directory']/split/'direct_cr_predictions.parquet'
                new.parent.mkdir(parents=True, exist_ok=True)
                frame.assign(cif_365d=[.1,.9]).to_parquet(new, index=False)
                (root/'completed').mkdir(exist_ok=True)
                (root/'completed'/f'{model}.json').write_text(json.dumps(dict(status='evaluated', config_sha256=model, files=[])))
                declarations.append(dict(artifact=artifact_spec, action='replace', job=model))
            else:
                declarations.append(dict(artifact=artifact_spec, action='reuse'))
    source = analysis_source(tmp_path, [d['artifact'] for d in declarations])
    cfg = read(source)
    cfg.update(patient_metadata=str(metadata_path), estimand='cif_ipcw', bootstrap_replicates=10,
               analysis_horizons_days=[365], performance_min_cases=1, performance_min_controls=1)
    source.write_text(yaml.safe_dump(cfg))
    extra = copy.deepcopy(declarations)
    for declaration in extra:
        declaration['artifact'].update(probability_prefix='cif_', include_horizons_days=[365])
    report = prepare_core(root, dict(jobs=jobs), [dict(source=str(source), artifacts=declarations),
                                               dict(source=str(source), artifacts=extra)])
    monkeypatch.setenv('OPERA_ANALYSIS_WORKERS', '1')
    frame, context = prepare_analysis_predictions(read(report['analysis']), 'cif_ipcw')
    assert {'J_L','UNCORRECTED_J_L','J_E','XP'} <= set(frame.model)
    assert context['contrasts']['CORRECTION_J_L'] == 'gain(J_L,UNCORRECTED_J_L)'
    assert context['selection'].empty
