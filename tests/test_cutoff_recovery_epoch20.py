import copy
import json
from pathlib import Path

import pytest
import yaml

from opera.run import cutoff_recovery_epoch20 as m
from opera.run.prepare_paper_run_bundle import write_bundle
from opera.run.finish_figure_inputs import sha


def prepare_main(root, existing_cohort=True):
    entries = []
    for family, origin, model, epochs in [('cohort', 'L', 'J_L', 10),
        ('adapted', 'EA', 'J_EA', 10), ('cohort', 'L', 'J_OA_OWN_L', 10),
        ('adapted', 'EA', 'R_EA', 10),
        *([('cohort', 'L', 'J_L_epoch20', 20)] if existing_cohort else [])]:
        config = dict(seed=42, supervision_factorial=dict(regime='J'), model=dict(freeze_encoder=False),
            training=dict(learning_rate=.0005, encoder_lr_multiplier=.05, epochs=30),
            paths=dict(vocabulary=f'/{family}/vocab.pt'),
            competing_risk=dict(readout_mode='outcome_attention' if model in {'J_OA_OWN_L', 'R_EA'} else 'shared',
                attention_own_rank=8, attention_own_disease=model in {'J_OA_OWN_L', 'R_EA'}),
            dapt_ckpt=str(root/family/'pretraining/version_0'/('epoch_010.ckpt' if epochs == 10 else 'last.ckpt')),
            cutoff_recovery=dict(exclusive_cutoff='2022-01-01', expected_epochs=epochs,
                                 export_embeddings=epochs == 10))
        entries.append(dict(name=model, origin=origin, phase='supervision', seed=42, condition={},
                            config=config, recovery_models=[model]))
    bundle = root/'bundles/registered'
    manifest = write_bundle(entries, bundle, provenance={})
    jobs = {}
    for row, entry in zip(manifest['runs'], entries):
        jobs[row['name']] = dict(row=row, models=entry['recovery_models'],
            family='cohort' if row['origin'] == 'L' else 'adapted',
            pretraining_epochs=entry['config']['cutoff_recovery']['expected_epochs'],
            priority=40 if row['name'].endswith('epoch20') else 0,
            splits=['held_out', 'tuning'])
    plan = dict(bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'), jobs=jobs)
    (root/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    return plan


def test_preparation_reuses_cohort20_and_clones_adapted10_settings(tmp_path):
    plan = prepare_main(tmp_path)
    frozen = (tmp_path/'queue_plan.yaml').read_bytes()
    receipt = m.prepare(tmp_path)
    cohort, adapted = receipt['fits']
    assert cohort['reused_registered_fit'] and cohort['queue_root'] == str(tmp_path)
    assert cohort['job'] == 'J_L_epoch20'
    assert not adapted['reused_registered_fit']
    base, mini, job, config = m.fit_details(adapted)
    source = m.read(Path(plan['bundle'])/plan['jobs']['J_EA']['row']['config_path'])
    assert config['training'] == source['training']
    assert config['paths'] == source['paths']
    assert config['dapt_ckpt'] == str(tmp_path/'adapted/pretraining/version_0/last.ckpt')
    assert config['cutoff_recovery']['expected_epochs'] == 20
    assert job['models'] == ['J_EA_epoch20'] and job['splits'] == ['held_out', 'tuning']
    assert m.scientific_recipe(config) == m.scientific_recipe(source)
    assert m.prepare(tmp_path) == receipt
    assert (tmp_path/'queue_plan.yaml').read_bytes() == frozen


def test_missing_registered_cohort20_is_added_once_without_reusing_old_weights(tmp_path):
    prepare_main(tmp_path, existing_cohort=False)
    receipt = m.prepare(tmp_path)
    assert not any(r['reused_registered_fit'] for r in receipt['fits'])
    plans = [m.fit_details(r)[1] for r in receipt['fits']]
    assert len(plans[0]['jobs']) == 2
    assert m.prepare(tmp_path) == receipt


def test_opera_is_an_additive_extension_and_preserves_joint_fits(tmp_path):
    plan = prepare_main(tmp_path)
    joint = m.prepare(tmp_path)
    frozen_joint = (tmp_path/'epoch20_priority/manifest.yaml').read_bytes()
    frozen_plan = (tmp_path/'epoch20_priority/additional_fits/queue_plan.yaml').read_bytes()
    extension = m.prepare(tmp_path, 'opera')
    assert {r['model'] for r in m.registry(tmp_path)['fits']} == {
        'J_L_epoch20', 'J_EA_epoch20', 'J_OA_OWN_L_epoch20', 'R_EA_epoch20'}
    for reference in extension['fits']:
        base, _, job, config = m.fit_details(reference)
        assert 'opera_extension' in str(base)
        source_row = plan['jobs'][reference['reference_model']]['row']
        source = m.read(Path(plan['bundle'])/source_row['config_path'])
        assert m.scientific_recipe(config) == m.scientific_recipe(source)
        assert config['competing_risk'] == source['competing_risk']
        assert config['cutoff_recovery']['expected_epochs'] == 20
        assert job['splits'] == ['held_out', 'tuning']
    assert m.prepare(tmp_path, 'opera') == extension
    assert m.prepare(tmp_path) == joint
    assert (tmp_path/'epoch20_priority/manifest.yaml').read_bytes() == frozen_joint
    assert (tmp_path/'epoch20_priority/additional_fits/queue_plan.yaml').read_bytes() == frozen_plan


def test_urgent_job_uses_same_claim_and_completion_receipt(tmp_path, monkeypatch):
    prepare_main(tmp_path)
    receipt = m.prepare(tmp_path)
    reference = receipt['fits'][0]
    done = set()
    monkeypatch.setattr(m, 'completed', lambda root, digest, job: digest in done)
    monkeypatch.setattr(m, 'encoder_ready', lambda config: True)
    from opera.run import paper_worker
    monkeypatch.setattr(paper_worker, 'record_attempt', lambda *a: None)
    calls = []
    def execute(cmd, **kwargs):
        calls.append(cmd)
        done.add(cmd[cmd.index('--job')+1])
        return None
    monkeypatch.setattr(m.subprocess, 'run', execute)
    assert m.try_one(tmp_path, 'test-worker', 'cohort') == 'processed'
    assert calls[0][calls[0].index('--root')+1] == str(tmp_path)
    assert m.try_one(tmp_path, 'test-worker', 'cohort') == 'waiting_or_finished'
    assert len(calls) == 1
    run = m.fit_details(reference)[0]/'neural_runs'/m.fit_details(reference)[2]['row']['run_directory']
    assert not (run/'.worker_claim.json').exists()


def test_urgent_processing_waits_for_epoch20_and_respects_other_worker_claim(tmp_path, monkeypatch):
    prepare_main(tmp_path)
    receipt = m.prepare(tmp_path)
    monkeypatch.setattr(m, 'completed', lambda *a: False)
    monkeypatch.setattr(m, 'encoder_ready', lambda *a: False)
    assert m.try_one(tmp_path, 'worker', 'adapted') == 'waiting_or_finished'
    monkeypatch.setattr(m, 'encoder_ready', lambda *a: True)
    base, _, job, _ = m.fit_details(receipt['fits'][1])
    run = base/'neural_runs'/job['row']['run_directory']
    run.mkdir(parents=True)
    (run/'.worker_claim.json').write_text('{}')
    assert m.try_one(tmp_path, 'worker', 'adapted') == 'waiting_or_finished'


def test_epoch20_analysis_compares_corrected_encoders_only_and_keeps_baselines(tmp_path, monkeypatch):
    plan = prepare_main(tmp_path)
    receipt = m.prepare(tmp_path)
    manifest = tmp_path/'contrasts.yaml'
    manifest.write_text(yaml.safe_dump(dict(essential_contrasts=dict(main={})) ))
    source = tmp_path/'source.yaml'
    source.write_text(yaml.safe_dump(dict(contrast_manifest=str(manifest), cell_metadata='/frozen/cells.csv')))
    inventory = tmp_path/'registered.yaml'
    inventory.write_text(yaml.safe_dump([dict(source=str(source), artifacts=[dict(artifact=dict(
        model=model, seed=42, split=split)) for model in ('J_L', 'J_EA', 'J_E', 'X', 'XP', 'R_EA')
        for split in ('tuning', 'held_out')])]))
    plan.update(analyses=str(inventory))
    # Update the synthetic parent identity before preparing the immutable registry.
    (tmp_path/'epoch20_priority/manifest.yaml').unlink()
    (tmp_path/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    m.prepare(tmp_path)
    monkeypatch.setattr(m, 'completed', lambda *a: True)
    from opera.run import cutoff_recovery_results as results
    artifacts = [dict(model=model, split=split, seed=42, path=f'/{model}/{split}/predictions.parquet')
        for model in ('J_L', 'J_EA', 'J_E', 'X', 'XP', 'R_EA') for split in ('tuning', 'held_out')]
    monkeypatch.setattr(results, 'rebound_artifacts', lambda *a: (copy.deepcopy(artifacts), set(), [], []))
    (tmp_path/'analyses').mkdir()
    report = m.prepare_analysis(tmp_path)
    config = m.read(report['analysis'])
    contrasts = m.read(config['contrast_manifest'])['essential_contrasts']['corrected_epoch20']
    assert contrasts['ADAPTED_20_MINUS_10'] == 'gain(J_EA_epoch20,J_EA)'
    assert contrasts['J_EA_epoch20_VS_XP'] == 'gain(J_EA_epoch20,XP)'
    assert {a['model'] for a in config['artifacts']} >= {'J_L_epoch20', 'J_EA_epoch20', 'XP'}
    assert config['strategy_candidates'] == []


def test_joint_results_do_not_wait_for_opera_and_interaction_uses_paired_gaps(tmp_path, monkeypatch):
    plan = prepare_main(tmp_path)
    manifest = tmp_path/'contrasts.yaml'
    manifest.write_text(yaml.safe_dump(dict(essential_contrasts=dict(main={}))))
    source = tmp_path/'source.yaml'
    source.write_text(yaml.safe_dump(dict(contrast_manifest=str(manifest), cell_metadata='/frozen/cells.csv')))
    models = ('J_L', 'J_EA', 'J_E', 'J_OA_OWN_L', 'X', 'XP', 'R_EA')
    artifacts = [dict(model=model, split=split, seed=42, path=f'/{model}/{split}/predictions.parquet')
        for model in models for split in ('tuning', 'held_out')]
    inventory = tmp_path/'registered.yaml'
    inventory.write_text(yaml.safe_dump([dict(source=str(source), artifacts=[dict(artifact=a) for a in artifacts])]))
    plan.update(analyses=str(inventory))
    (tmp_path/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    joint = m.prepare(tmp_path)
    m.prepare(tmp_path, 'opera')
    joint_keys = {r['job'] for r in joint['fits']}
    monkeypatch.setattr(m, 'completed', lambda root, digest, job: digest in joint_keys)
    from opera.run import cutoff_recovery_results as results
    monkeypatch.setattr(results, 'rebound_artifacts', lambda *a: (copy.deepcopy(artifacts), set(), [], []))
    (tmp_path/'analyses').mkdir()
    assert m.prepare_analysis(tmp_path)['status'] == 'ready'
    assert m.prepare_analysis(tmp_path, 'opera')['status'] == 'waiting'
    monkeypatch.setattr(m, 'completed', lambda *a: True)
    report = m.prepare_analysis(tmp_path, 'opera')
    config = m.read(report['analysis'])
    assert 'epoch20_architecture_check' in report['analysis']
    contrasts = m.read(config['contrast_manifest'])['essential_contrasts']['corrected_epoch20']
    assert contrasts['ARCHITECTURE_ADAPTED20'] == 'gain(R_EA_epoch20,J_EA_epoch20)'
    assert contrasts['ARCH_GAIN_CHANGE_ADAPTED'] == 'gain(R_EA_epoch20,J_EA_epoch20)-gain(R_EA,J_EA)'
    assert contrasts['ARCH_GAIN_CHANGE_COHORT'] == 'gain(J_OA_OWN_L_epoch20,J_L_epoch20)-gain(J_OA_OWN_L,J_L)'


def test_focused_comparison_lane_runs_only_the_requested_analysis(tmp_path, monkeypatch):
    import sys
    from opera.run import cutoff_recovery_results as results
    directory = tmp_path/'analyses/epoch20_architecture_check'
    monkeypatch.setattr(sys, 'argv', ['epoch20', 'compare', '--root', str(tmp_path)])
    monkeypatch.setattr(m, 'prepare_analysis', lambda root, architecture: dict(
        status='ready', analysis=str(directory/'analysis.yaml')) if architecture == 'opera' else None)
    calls = []
    monkeypatch.setattr(results, 'run_analysis', lambda path: calls.append(('analysis', path)))
    monkeypatch.setattr(results, 'package', lambda path: calls.append(('package', path)))
    m.main()
    assert calls == [('analysis', directory), ('package', tmp_path)]


def test_focused_comparison_lane_does_not_start_when_evaluations_are_missing(tmp_path, monkeypatch):
    import sys
    from opera.run import cutoff_recovery_results as results
    monkeypatch.setattr(sys, 'argv', ['epoch20', 'compare', '--root', str(tmp_path)])
    monkeypatch.setattr(m, 'prepare_analysis', lambda *a: dict(status='waiting', models=['R_EA_epoch20']))
    monkeypatch.setattr(results, 'run_analysis', lambda *a: pytest.fail('No analysis before evaluations'))
    with pytest.raises(SystemExit) as error:
        m.main()
    assert error.value.code == 3
