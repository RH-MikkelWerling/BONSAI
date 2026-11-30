import copy
import math
from pathlib import Path

import pytest
import yaml

from opera.run import reading_gate_check as m
from opera.run.finish_figure_inputs import sha
from opera.run.prepare_paper_run_bundle import write_bundle


def prepare_main(root):
    """Synthetic corrected queue: J_EA and the J_OA_OWN-design R_EA (epoch-10 encoder)."""
    entries = []
    for model in ('J_EA', 'R_EA'):
        opera = model == 'R_EA'
        config = dict(seed=42, supervision_factorial=dict(regime='J'), model=dict(freeze_encoder=False),
            training=dict(learning_rate=.0005, encoder_lr_multiplier=.05, epochs=30),
            paths=dict(vocabulary='/adapted/vocab.pt'),
            competing_risk=dict(readout_mode='outcome_attention' if opera else 'shared',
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


def _source(plan, model='R_EA'):
    return m.read(Path(plan['bundle'])/plan['jobs'][model]['row']['config_path'])


def test_preparation_clones_registered_r_ea_and_changes_only_the_reading(tmp_path):
    plan = prepare_main(tmp_path)
    frozen = (tmp_path/'queue_plan.yaml').read_bytes()
    receipt = m.prepare(tmp_path)
    assert receipt['scope'] == 'Exploratory post-test reading check; no primary alias changes'
    assert receipt['model'] == 'R_EA_GATE' and receipt['reference_job'] == 'R_EA'
    base, job, path, config = m.fit_details(receipt)
    assert base == tmp_path/'reading_gate_check'
    source = _source(plan)
    assert m.changed_keys(source, config) == {('competing_risk', k) for k in m.CHANGES}
    risk = config['competing_risk']
    assert math.tanh(risk['outcome_attention_gate_init']) == pytest.approx(0.5)
    assert risk['outcome_attention_query_init_std'] == 1.0
    assert risk['outcome_attention_no_weight_decay'] is True
    assert config['dapt_ckpt'] == source['dapt_ckpt'] and config['seed'] == 42
    assert config['training'] == source['training']
    assert job['models'] == ['R_EA_GATE'] and job['splits'] == ['held_out', 'tuning']
    assert job['removal_splits'] == [] and job['pretraining_epochs'] == 10
    # Idempotent, and registered queue/configs untouched.
    assert m.prepare(tmp_path) == receipt
    assert (tmp_path/'queue_plan.yaml').read_bytes() == frozen
    assert m.read(Path(plan['bundle'])/plan['jobs']['R_EA']['row']['config_path']) == source


def test_changed_add_on_is_refused(tmp_path):
    prepare_main(tmp_path)
    receipt = m.prepare(tmp_path)
    _, job, path, config = m.fit_details(receipt)
    bundle = tmp_path/'reading_gate_check/bundles/reading_gate'
    config_file = bundle/job['row']['config_path']
    edited = copy.deepcopy(config)
    edited['competing_risk']['outcome_attention_query_init_std'] = 0.5
    config_file.write_text('# @package _global_\n' + yaml.safe_dump(edited, sort_keys=False))
    with pytest.raises(ValueError):
        m.prepare(tmp_path)


def test_recipe_requires_the_outcome_attention_own_design():
    source = dict(seed=42, competing_risk=dict(readout_mode='outcome_attention'))
    with pytest.raises(ValueError, match='J_OA_OWN'):
        m.reading_recipe(source)
    source = dict(seed=42, competing_risk=dict(readout_mode='outcome_attention', attention_own_corrections=True,
                                               outcome_attention_query_rank=8))
    with pytest.raises(ValueError, match='query_rank'):
        m.reading_recipe(source)


def test_fit_uses_the_normal_claim_and_receipt_path(tmp_path, monkeypatch):
    prepare_main(tmp_path)
    receipt = m.prepare(tmp_path)
    done = set()
    monkeypatch.setattr(m, 'completed', lambda root, digest, job: digest in done)
    monkeypatch.setattr(m, 'encoder_ready', lambda config: True)
    from opera.run import paper_worker
    monkeypatch.setattr(paper_worker, 'record_attempt', lambda *a: None)
    calls = []

    def execute(cmd, **kwargs):
        calls.append(cmd)
        done.add(cmd[cmd.index('--job')+1])
    monkeypatch.setattr(m.subprocess, 'run', execute)
    assert m.fit(tmp_path, 'worker') == 'evaluated'
    assert calls[0][3:5] == ['opera.run.cutoff_recovery_worker', 'one-job']
    assert calls[0][calls[0].index('--root')+1] == str(tmp_path/'reading_gate_check')
    assert m.fit(tmp_path, 'worker') == 'evaluated' and len(calls) == 1
    assert m.status(tmp_path)['fit'] == 'evaluated'


def test_fit_waits_for_another_workers_claim(tmp_path, monkeypatch):
    prepare_main(tmp_path)
    receipt = m.prepare(tmp_path)
    monkeypatch.setattr(m, 'completed', lambda *a: False)
    monkeypatch.setattr(m, 'encoder_ready', lambda *a: True)
    base, job, _, _ = m.fit_details(receipt)
    run = base/'neural_runs'/job['row']['run_directory']
    run.mkdir(parents=True)
    (run/'.worker_claim.json').write_text('{}')
    assert m.fit(tmp_path, 'worker') == 'claimed_elsewhere'


def test_analysis_pairs_r_ea_gate_with_registered_corrected_predictions(tmp_path, monkeypatch):
    plan = prepare_main(tmp_path)
    manifest = tmp_path/'contrasts.yaml'
    manifest.write_text(yaml.safe_dump(dict(essential_contrasts=dict(main={'OLD': 'gain(R_EA,J_EA)'}))))
    source = tmp_path/'source.yaml'
    source.write_text(yaml.safe_dump(dict(contrast_manifest=str(manifest), cell_metadata='/frozen/cells.csv',
                                          bootstrap=dict(replicates=2000))))
    models = ('J_L', 'J_EA', 'J_E', 'X', 'XP', 'R_EA')
    artifacts = [dict(model=model, split=split, seed=42, path=f'/{model}/{split}/predictions.parquet')
                 for model in models for split in ('tuning', 'held_out')]
    inventory = tmp_path/'registered.yaml'
    inventory.write_text(yaml.safe_dump([dict(source=str(source), artifacts=[dict(artifact=a) for a in artifacts])]))
    plan.update(analyses=str(inventory), analyses_sha256=m.sha(inventory))
    (tmp_path/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    receipt = m.prepare(tmp_path)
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
    report = m.prepare_analysis(tmp_path)
    assert set(captured) == {'R_EA', 'J_EA', 'X', 'XP'}
    config = m.read(report['analysis'])
    assert report['analysis'].startswith(str(tmp_path/'reading_gate_check/analysis'))
    assert config['bootstrap'] == dict(replicates=2000) and config['cell_metadata'] == '/frozen/cells.csv'
    contrasts = m.read(config['contrast_manifest'])['essential_contrasts']
    assert contrasts == {'reading_gate_check': {
        'GATE_MINUS_R_EA': 'gain(R_EA_GATE,R_EA)', 'GATE_MINUS_J_EA': 'gain(R_EA_GATE,J_EA)',
        'ARCHITECTURE_ADAPTED': 'gain(R_EA,J_EA)', 'R_EA_GATE_VS_X': 'gain(R_EA_GATE,X)',
        'R_EA_VS_X': 'gain(R_EA,X)', 'R_EA_GATE_VS_XP': 'gain(R_EA_GATE,XP)', 'R_EA_VS_XP': 'gain(R_EA,XP)'}}
    gate = [a for a in config['artifacts'] if a['model'] == 'R_EA_GATE']
    assert sorted(a['split'] for a in gate) == ['held_out', 'tuning']
    assert all(a['format'] == 'direct_cif' and str(base/'predictions') in a['path'] for a in gate)
    # The registered recovery analyses are not touched.
    assert not (tmp_path/'analyses').exists()


def test_package_refuses_before_results(tmp_path):
    prepare_main(tmp_path)
    m.prepare(tmp_path)
    with pytest.raises(ValueError, match='analysis not complete'):
        m.package(tmp_path)


def test_reading_parameters_report_gates_query_norms_and_layernorm_scale(tmp_path):
    import torch
    from test_reading_gate_options import _build, GATE
    model, _ = _build(outcome_attention_gate_init=GATE, outcome_attention_query_init_std=1.0)
    state = {f'model.{k}': v for k, v in model.state_dict().items()}
    state['model.encoder.layernorm.weight'] = torch.full((16,), 2.0)
    state['model.encoder.layernorm.bias'] = torch.zeros(16)
    torch.save(dict(state_dict=state, hyper_parameters=dict(outcome_names=['x', 'y'])), tmp_path/'best.ckpt')
    result = m.reading_parameters(tmp_path/'best.ckpt')
    assert result['outcomes'] == ['x', 'y'] and result['hidden_size'] == 16
    assert result['tanh_gate'] == pytest.approx([0.5, 0.5])
    assert result['expected_token_norm_unit_variance'] == pytest.approx(8.0)
    assert result['final_layernorm_gain_rms'] == pytest.approx(2.0)
