import copy
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch
import yaml

from opera.run import national20_check as m
from opera.run import prepare_cutoff_recovery
from opera.run.finish_figure_inputs import sha
from opera.run.prepare_paper_run_bundle import write_bundle

TOKENS = ['[PAD]', '[CLS]', '[SEP]', '[UNK]', '[MASK]', 'DIAGNOSIS//A', 'MEDICATION//B']


def _model(hidden=8, vocab=len(TOKENS)):
    from bonsai.modules.networks.bonsai_nets import BonsaiPretrain
    return BonsaiPretrain(vocab_size=vocab, max_seqlen=16, hidden_size=hidden, num_layers=1,
                          num_attention_heads=2, bias=False, dropout=0.0, attention_dropout=0.0,
                          causal=True, attn_type='sdpa', abspos_encoding='fourier')


def raw_checkpoint(path, *, epochs, hidden=8, vocab=len(TOKENS), seed=0):
    torch.manual_seed(seed)
    model = _model(hidden, vocab)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'hyper_parameters': {'model_config': model.hparams}, 'epoch': epochs - 1, 'global_step': 7 * epochs,
                'state_dict': {f'model.{k}': v for k, v in model.state_dict().items()}}, path)
    return path


def national_world(root):
    """Epoch-10 national export, registered J_E/R_E fits, corrected J_EA/R_EA jobs, inventory."""
    from bonsai.run.export_external_encoder import export_external_encoder
    national = root/'national'
    source_vocab = national/'source_vocab.pt'
    target_vocab = national/'external_sequences/vocabulary.pt'
    target_vocab.parent.mkdir(parents=True)
    torch.save({t: i for i, t in enumerate(TOKENS)}, source_vocab)
    torch.save({t: i for i, t in enumerate(reversed(TOKENS))}, target_vocab)
    raw10 = raw_checkpoint(national/'raw/national10.ckpt', epochs=10)
    export_external_encoder(raw10, source_vocab, target_vocab, national/'external_direct', seed=42)
    export10 = national/'external_direct/encoder.ckpt'
    # Registered national fits (unaffected by the cutoff damage; reused, not in the job plan).
    entries = []
    for model, readout in (('J', 'shared'), ('R', 'outcome_attention')):
        config = dict(seed=42, supervision_factorial=dict(regime='J'), model=dict(freeze_encoder=False),
                      training=dict(learning_rate=.0005, encoder_lr_multiplier=.05, epochs=30),
                      paths=dict(vocabulary=str(target_vocab)), competing_risk=dict(readout_mode=readout),
                      dapt_ckpt=str(export10), paper_run=dict(origin='E', seed=42))
        entries.append(dict(name=f'seed42/E/{model}', phase='external', origin='E', seed=42,
                            condition={}, config=config))
    direct = write_bundle(entries, national/'direct_fits', provenance={})
    declarations = []
    for row, model in zip(direct['runs'], ('J_E', 'R_E')):
        for split in ('held_out', 'tuning'):
            out = national/'predictions'/row['run_directory']/split
            out.mkdir(parents=True)
            (out/'direct_cr_predictions.parquet').write_text('')
            (out/'evaluation_complete.json').write_text(json.dumps(dict(inputs=dict(config_sha256=row['config_sha256']))))
            declarations.append(dict(action='reuse', artifact=dict(model=model, split=split, seed=42,
                                     path=str(out/'direct_cr_predictions.parquet'))))
    # Corrected adapted jobs in the recovery plan.
    adapted_entries = []
    for model in ('J_EA', 'R_EA'):
        config = dict(seed=42, supervision_factorial=dict(regime='J'), model=dict(freeze_encoder=False),
                      training=dict(learning_rate=.0005, encoder_lr_multiplier=.05, epochs=30),
                      paths=dict(vocabulary=str(target_vocab)),
                      competing_risk=dict(readout_mode='outcome_attention' if model == 'R_EA' else 'shared'),
                      dapt_ckpt=str(root/'adapted/pretraining/version_0/epoch_010.ckpt'),
                      paper_run=dict(origin='EA', seed=42, direct_external_checkpoint=str(export10)),
                      cutoff_recovery=dict(exclusive_cutoff='2022-01-01', expected_epochs=10, export_embeddings=True))
        adapted_entries.append(dict(name=model, origin='EA', phase='supervision', seed=42, condition={},
                                    config=config, recovery_models=[model]))
    bundle = root/'bundles/registered'
    manifest = write_bundle(adapted_entries, bundle, provenance={})
    jobs = {row['name']: dict(row=row, models=[row['name']], family='adapted', pretraining_epochs=10,
                              priority=0, splits=['held_out', 'tuning', 'train'], removal_splits=[])
            for row in manifest['runs']}
    for model in ('J_EA', 'R_EA'):
        for split in ('held_out', 'tuning'):
            declarations.append(dict(action='replace', job=model,
                                     artifact=dict(model=model, split=split, seed=42, path=f'/old/{model}/{split}.parquet')))
    for model in ('X', 'XP'):
        for split in ('held_out', 'tuning'):
            path = root/'tabular'/model/f'{split}.csv'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('')
            declarations.append(dict(action='reuse', artifact=dict(model=model, split=split, seed=42, path=str(path))))
    contrast_manifest = root/'contrasts.yaml'
    contrast_manifest.write_text(yaml.safe_dump(dict(essential_contrasts=dict(main={'OLD': 'gain(R_EA,J_EA)'}))))
    source = root/'source_analysis.yaml'
    source.write_text(yaml.safe_dump(dict(contrast_manifest=str(contrast_manifest))))
    inventory = root/'analysis_inventory.yaml'
    inventory.write_text(yaml.safe_dump([dict(source=str(source), source_sha256=sha(source), artifacts=declarations)]))
    plan = dict(bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'), jobs=jobs,
                analyses=str(inventory), analyses_sha256=sha(inventory))
    (root/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    return dict(national=national, export10=export10, source_vocab=source_vocab, target_vocab=target_vocab,
                raw10=raw10, plan=plan)


@pytest.fixture
def world(tmp_path, monkeypatch):
    info = national_world(tmp_path)
    monkeypatch.setattr(prepare_cutoff_recovery, 'NATIONAL_SHA', sha(info['export10']))
    info['raw20'] = raw_checkpoint(tmp_path/'incoming/national20.ckpt', epochs=20, seed=1)
    return info


def _prepare(root, world, **kwargs):
    return m.prepare(root, world['raw20'], national_root=world['national'], **kwargs)


# ── Config derivation ─────────────────────────────────────────────────────

def test_prepare_changes_only_the_national_checkpoint(tmp_path, world):
    frozen = (tmp_path/'queue_plan.yaml').read_bytes()
    receipt = _prepare(tmp_path, world)
    assert receipt['national20']['completed_epochs'] == 20
    assert receipt['national20']['sha256'] == sha(world['raw20'])
    assert receipt['national10']['export_sha256'] == sha(world['export10'])
    assert receipt['national10']['raw_completed_epochs'] == 10
    assert {f['model'] for f in receipt['fits']} == {'J_E_epoch20', 'R_E_epoch20'}
    export = Path(receipt['export']['path'])
    assert export == tmp_path/'national20_check/encoders/national20_direct/encoder.ckpt'
    for fit in receipt['fits']:
        assert fit['changes'] == ['dapt_ckpt']
        base, job, _, config = m.fit_details(fit)
        source = m.read(fit['reference_config'])
        assert m.changed_paths(source, config) == {('dapt_ckpt',)}
        assert config['dapt_ckpt'] == str(export)
        assert job['models'] == [fit['model']] and job['splits'] == ['held_out', 'tuning']
        assert job['pretraining_epochs'] == 20 and job['row']['origin'] == 'E'
        assert base == tmp_path/'national20_check/national_fits'
        assert m.national_ready(receipt, config)
    # Idempotent; registered queue and configs untouched.
    assert _prepare(tmp_path, world) == receipt
    assert (tmp_path/'queue_plan.yaml').read_bytes() == frozen


def test_derivations_refuse_any_other_change():
    source = dict(seed=42, model=dict(freeze_encoder=False), training=dict(epochs=30),
                  dapt_ckpt='/n10.ckpt', paper_run=dict(origin='E', seed=42))
    assert m.national_recipe(source, '/n20.ckpt')['dapt_ckpt'] == str(Path('/n20.ckpt').resolve())
    edited = copy.deepcopy(source)
    edited['training']['epochs'] = 31
    with pytest.raises(ValueError, match='beyond'):
        m.require_only(source, dict(edited, dapt_ckpt='/n20.ckpt'), m.NATIONAL_CHANGES, 'x')
    with pytest.raises(ValueError, match='identical'):
        m.require_only(source, copy.deepcopy(source), m.NATIONAL_CHANGES, 'x')
    with pytest.raises(ValueError, match='seed-42'):
        m.national_recipe(dict(source, seed=43), '/n20.ckpt')
    with pytest.raises(ValueError, match='resume'):
        m.national_recipe(dict(source, source_opera_ckpt='/x.ckpt'), '/n20.ckpt')
    # Added or removed keys count as changes.
    assert m.changed_paths(dict(a=1), dict(a=1, b=dict(c=2))) == {('b', 'c')}
    adapted = dict(source, dapt_ckpt='/root/adapted/pretraining/version_0/epoch_010.ckpt',
                   paper_run=dict(origin='EA', seed=42, direct_external_checkpoint='/n10.ckpt'),
                   cutoff_recovery=dict(exclusive_cutoff='2022-01-01', expected_epochs=10, export_embeddings=True))
    candidate = m.adapted_recipe(adapted, '/new/epoch_010.ckpt', '/n20.ckpt')
    assert m.changed_paths(adapted, candidate) == set(m.ADAPTED_CHANGES)
    with pytest.raises(ValueError, match='epoch-10'):
        m.adapted_recipe(dict(adapted, dapt_ckpt='/root/adapted/pretraining/version_0/last.ckpt'), '/a', '/b')
    dapt = dict(paths=dict(initialization_ckpt='/n10.ckpt', initialization_vocab='/v.pt', ckpt_path=None,
                           vocab='/cohort.pt'),
                training=dict(epochs=20, checkpoint_milestone_epochs=[10], recovery_cutoff_audit=True,
                              cutoff_date=dict(year=2022, month=1, day=1)))
    new = m.dapt_recipe(dapt, '/n20.ckpt', '/v20.pt')
    assert m.changed_paths(dapt, new) == set(m.DAPT_CHANGES)
    assert new['training'] == dapt['training']
    with pytest.raises(ValueError, match='milestone'):
        m.dapt_recipe(dict(dapt, training=dict(dapt['training'], checkpoint_milestone_epochs=[])), '/a', '/b')


def test_changed_add_on_config_is_refused(tmp_path, world):
    receipt = _prepare(tmp_path, world)
    _, job, path, config = m.fit_details(receipt['fits'][0])
    config['training']['epochs'] = 99
    path.write_text('# @package _global_\n' + yaml.safe_dump(config, sort_keys=False))
    with pytest.raises(ValueError):
        _prepare(tmp_path, world)


# ── Checkpoint compatibility ──────────────────────────────────────────────

@pytest.mark.parametrize('kwargs, message', [
    (dict(epochs=10), 'completed epochs'),
    (dict(epochs=20, hidden=16), 'hidden_size'),
    (dict(epochs=20, vocab=len(TOKENS) + 1), 'rows'),
])
def test_incompatible_national_checkpoint_is_refused(tmp_path, world, kwargs, message):
    bad = raw_checkpoint(tmp_path/'incoming/bad.ckpt', seed=3, **kwargs)
    with pytest.raises(ValueError, match=message):
        m.prepare(tmp_path, bad, national_root=world['national'])
    assert not (tmp_path/'national20_check/manifest.yaml').exists()
    assert not (tmp_path/'national20_check/encoders/national20_direct').exists()


def test_different_vocabulary_mapping_is_refused(tmp_path, world):
    other = tmp_path/'incoming/vocab.pt'
    torch.save({t: i for i, t in enumerate(TOKENS[:5] + TOKENS[:4:-1])}, other)
    with pytest.raises(ValueError, match='vocabulary'):
        m.prepare(tmp_path, world['raw20'], source_vocab=other, national_root=world['national'])


def _strip_epoch(path):
    data = torch.load(path, map_location='cpu', weights_only=False)
    data.pop('epoch'); data.pop('global_step')
    torch.save(data, path)
    return path


def test_weights_only_checkpoint_needs_declared_epochs(tmp_path, world):
    _strip_epoch(world['raw20'])
    with pytest.raises(ValueError, match='declared-epochs'):
        _prepare(tmp_path, world)
    receipt = _prepare(tmp_path, world, declared_epochs=20)
    assert receipt['national20']['completed_epochs'] == 20
    assert receipt['national20']['epochs_source'] == 'declared'


def test_declared_epochs_cannot_contradict_the_checkpoint(tmp_path, world):
    with pytest.raises(ValueError, match='contradicts'):
        _prepare(tmp_path, world, declared_epochs=10)
    assert _prepare(tmp_path, world, declared_epochs=20)['national20']['epochs_source'] == 'checkpoint_epoch'


def test_epochs_from_sidecar_metadata(tmp_path, world):
    _strip_epoch(world['raw20'])
    (world['raw20'].parent/'checkpoint_metadata.json').write_text(json.dumps(dict(extra=dict(completed_epochs=20))))
    receipt = _prepare(tmp_path, world)
    assert receipt['national20']['completed_epochs'] == 20
    assert receipt['national20']['epochs_source'] == 'sidecar_metadata'


def test_epoch10_checkpoint_itself_and_exports_are_refused(tmp_path, world):
    with pytest.raises(ValueError):
        m.prepare(tmp_path, world['raw10'], national_root=world['national'], expected_epochs=10)
    with pytest.raises(ValueError, match='raw national'):
        m.prepare(tmp_path, world['export10'], national_root=world['national'])


def test_registered_national_encoder_must_be_verified(tmp_path, world, monkeypatch):
    monkeypatch.setattr(prepare_cutoff_recovery, 'NATIONAL_SHA', '0' * 64)
    with pytest.raises(ValueError, match='verified epoch-10'):
        _prepare(tmp_path, world)


# ── Fitting ───────────────────────────────────────────────────────────────

def test_fit_uses_the_normal_claim_and_receipt_path(tmp_path, world, monkeypatch):
    receipt = _prepare(tmp_path, world)
    done = set()
    monkeypatch.setattr(m, 'completed', lambda root, digest, job: digest in done)
    from opera.run import paper_worker
    monkeypatch.setattr(paper_worker, 'record_attempt', lambda *a: None)
    calls = []

    def execute(cmd, **kwargs):
        calls.append(cmd)
        done.add(cmd[cmd.index('--job') + 1])
    monkeypatch.setattr(m.subprocess, 'run', execute)
    fits, ready = m.national_fits(tmp_path)
    records = m.fit_loop(fits, ready, 'TEST', wait_hours=0.01, poll_seconds=0)
    assert {r['status'] for r in records} == {'evaluated'} and len(calls) == 2
    assert all(c[3:5] == ['opera.run.cutoff_recovery_worker', 'one-job'] for c in calls)
    assert all(c[c.index('--root') + 1] == str(tmp_path/'national20_check/national_fits') for c in calls)
    assert m.status(tmp_path)['fits'][0]['status'] == 'evaluated'


def test_cutoff_recovery_worker_tolerates_national_recipes_without_recovery_block():
    import inspect
    from opera.run import cutoff_recovery_worker
    assert "raw.get('cutoff_recovery') or {}" in inspect.getsource(cutoff_recovery_worker.one_job)


def _adapted_root(tmp_path, world):
    """Corrected adaptation recipe as prepare_cutoff_recovery writes it."""
    population, vocab = tmp_path/'population.parquet', world['target_vocab']
    population.write_text('p')
    cfg = dict(model=dict(hidden_size=8), paths=dict(initialization_ckpt=str(world['export10']),
               initialization_vocab=str(world['national']/'external_direct/vocabulary.pt'), ckpt_path=None,
               population=str(population), vocab=str(vocab)),
               training=dict(epochs=20, checkpoint_milestone_epochs=[10], recovery_cutoff_audit=True,
                             cutoff_date=dict(year=2022, month=1, day=1), auto_resume=True))
    (tmp_path/'adapted').mkdir(exist_ok=True)
    (tmp_path/'adapted/config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    inputs = {f: dict(path=str(p), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
              for f, p in (('population', population), ('vocab', vocab))}
    (tmp_path/'encoder_preparation.yaml').write_text(yaml.safe_dump(dict(adapted=dict(
        new_config_sha256=sha(tmp_path/'adapted/config.yaml'), inputs=inputs,
        population_sha256=sha(population), vocabulary_sha256=sha(vocab)))))
    return cfg


def test_adapted_stage_clones_dapt_and_fits_with_only_encoder_changes(tmp_path, world):
    receipt = _prepare(tmp_path, world)
    source = _adapted_root(tmp_path, world)
    adapted = m.prepare_adapted(tmp_path)
    dapt = m.read(tmp_path/'national20_check/encoders/adapted/config.yaml')
    assert m.changed_paths(source, dapt) == set(m.DAPT_CHANGES)
    assert dapt['paths']['initialization_ckpt'] == receipt['export']['path']
    assert dapt['training'] == source['training']
    assert {f['model'] for f in adapted['fits']} == {'J_EA_epoch20N', 'R_EA_epoch20N'}
    for fit in adapted['fits']:
        _, job, _, config = m.fit_details(fit)
        reference = m.read(fit['reference_config'])
        assert m.changed_paths(reference, config) == set(m.ADAPTED_CHANGES)
        assert config['dapt_ckpt'] == str(m.milestone_path(tmp_path))
        assert config['paper_run']['direct_external_checkpoint'] == receipt['export']['path']
        assert config['cutoff_recovery'] == reference['cutoff_recovery']
        assert job['splits'] == ['held_out', 'tuning'] and job['pretraining_epochs'] == 10
    assert m.prepare_adapted(tmp_path) == adapted
    m.dapt_guards(tmp_path, adapted)
    # Waits for the milestone, then becomes ready through the shared encoder_ready check.
    assert {r['status'] for r in m.fit_states(adapted['fits'], m.encoder_ready)} == {'waiting_for_encoder'}


def test_dapt_stops_after_the_epoch10_milestone(tmp_path, world, monkeypatch):
    _prepare(tmp_path, world)
    _adapted_root(tmp_path, world)
    published = []

    class Process:
        pid, returncode = 12345, None

        def poll(self):
            published.append(1)
            return self.returncode
    commands = []

    def popen(command, **kwargs):
        commands.append(command)
        return Process()
    stopped = []
    monkeypatch.setattr(m.subprocess, 'Popen', popen)
    monkeypatch.setattr(m, 'milestone_ready', lambda root: len(published) >= 2)
    monkeypatch.setattr(m, 'stop_group', lambda process: stopped.append(process))
    monkeypatch.setattr(m, 'finish_dapt', lambda root, adapted, stopped_at_milestone, wall_seconds=None:
                        dict(stopped_at_milestone=stopped_at_milestone))
    assert m.run_dapt(tmp_path, poll_seconds=0) == dict(stopped_at_milestone=True)
    assert commands[0][2:4] == ['-m', 'bonsai.run.pretrain'] and len(stopped) == 1
    assert commands[0][-1] == f'hydra.run.dir={tmp_path/"national20_check/encoders/adapted/pretraining"}'
    assert not (tmp_path/'national20_check/encoders/adapted/encoder.claim').exists()


# ── Contrasts and results ─────────────────────────────────────────────────

def test_contrast_list():
    core = m.contrast_family()
    assert core['NATIONAL20_MINUS_10_JOINT'] == 'gain(J_E_epoch20,J_E)'
    assert core['NATIONAL20_MINUS_10_OPERA'] == 'gain(R_E_epoch20,R_E)'
    assert core['NATIONAL20_VS_ADAPTED_JOINT'] == 'gain(J_E_epoch20,J_EA)'
    assert core['NATIONAL20_VS_ADAPTED_OPERA'] == 'gain(R_E_epoch20,R_EA)'
    assert core['ARCHITECTURE_NATIONAL20'] == 'gain(R_E_epoch20,J_E_epoch20)'
    for model in ('J_E_epoch20', 'R_E_epoch20'):
        for baseline in ('X', 'XP'):
            assert core[f'{model}_VS_{baseline}'] == f'gain({model},{baseline})'
    assert not any('epoch20N' in e for e in core.values())
    full = m.contrast_family(adapted=True)
    assert set(core) < set(full)
    assert full['ADAPTATION_AT_NATIONAL20_JOINT'] == 'gain(J_EA_epoch20N,J_E_epoch20)'
    assert full['ADAPTATION_AT_NATIONAL20_OPERA'] == 'gain(R_EA_epoch20N,R_E_epoch20)'
    assert full['ADAPTED_N20_MINUS_N10_OPERA'] == 'gain(R_EA_epoch20N,R_EA)'
    assert full['R_EA_epoch20N_VS_XP'] == 'gain(R_EA_epoch20N,XP)'
    # The existing adapted epoch-20 aliases are never reused.
    import re
    assert not any(re.search(r'\b[JR]_EA_epoch20\b', e) for e in full.values())


def _registered_recipe(tmp_path, world, strata=('support_bin', 'endpoint_group', 'subtype_size', 'cohort')):
    directory = tmp_path/'analyses/paper_registered_01'
    directory.mkdir(parents=True)
    held_out = [d['artifact'] for d in m.read(world['plan']['analyses'])[0]['artifacts']
                if d['artifact']['split'] == 'held_out' and d['action'] == 'reuse']
    recipe = dict(contrast_manifest=str(tmp_path/'contrasts.yaml'), estimand='equal_cell',
                  bootstrap_replicates=1000, bootstrap_seed=42, cell_metadata='/frozen/cells.csv',
                  cell_summary_strata=list(strata), artifacts=held_out, recovery_scope='paper_first')
    (directory/'analysis.yaml').write_text(yaml.safe_dump(recipe))
    return recipe


def _rebound(monkeypatch, tmp_path):
    from opera.run import cutoff_recovery_results as results

    def rebound(root, plan, declarations):
        items = []
        for d in declarations:
            item = copy.deepcopy(d['artifact'])
            if d['action'] == 'replace':
                item.update(path=str(tmp_path/'predictions'/item['model']/f'{item["split"]}.parquet'),
                            format='direct_cif', cohort_from_metadata=True)
            items.append(item)
        return items, set(), [], []
    monkeypatch.setattr(results, 'rebound_artifacts', rebound)


def _write_predictions(fits):
    for fit in fits:
        base, job, _, _ = m.fit_details(fit)
        for split in ('tuning', 'held_out'):
            target = base/'predictions'/job['row']['run_directory']/split/'direct_cr_predictions.parquet'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('')


def test_results_wait_while_fits_are_missing(tmp_path, world, monkeypatch):
    _prepare(tmp_path, world)
    report = m.results(tmp_path)
    assert report['status'] == 'waiting' and set(report['models']) == {'J_E_epoch20', 'R_E_epoch20'}
    monkeypatch.setattr('sys.argv', ['x', 'results', '--root', str(tmp_path)])
    with pytest.raises(SystemExit) as stop:
        m.main()
    assert stop.value.code == 3


def test_analysis_pairs_new_fits_with_registered_forecasts(tmp_path, world, monkeypatch):
    receipt = _prepare(tmp_path, world)
    _registered_recipe(tmp_path, world)
    monkeypatch.setattr(m, 'completed', lambda *a: True)
    _rebound(monkeypatch, tmp_path)
    _write_predictions(receipt['fits'])
    report = m.prepare_analysis(tmp_path)
    assert report['status'] == 'ready' and report['scope'] == 'core'
    config = m.read(report['analysis'])
    assert report['analysis'] == str(tmp_path/'national20_check/analysis_core/analysis.yaml')
    assert config['bootstrap_replicates'] == 1000 and config['estimand'] == 'equal_cell'
    assert config['cell_summary_strata'] == ['support_bin', 'endpoint_group', 'subtype_size', 'cohort']
    assert 'recovery_scope' not in config
    assert config['contrast_touch_models'] == ['J_E_epoch20', 'R_E_epoch20']
    contrasts = m.read(config['contrast_manifest'])['essential_contrasts']
    assert contrasts == {'national20_check': m.contrast_family()}
    models = {(a['model'], a['split']) for a in config['artifacts']}
    for model in ('J_E', 'R_E', 'J_EA', 'R_EA', 'X', 'XP', 'J_E_epoch20', 'R_E_epoch20'):
        assert {(model, 'held_out'), (model, 'tuning')} <= models
    new = [a for a in config['artifacts'] if a['model'].endswith('epoch20')]
    assert all(a['format'] == 'direct_cif' and 'national20_check/national_fits/predictions' in a['path'] for a in new)
    assert not (tmp_path/'analyses/national20_check').exists()


def test_analysis_refuses_a_recipe_without_the_registered_strata(tmp_path, world, monkeypatch):
    receipt = _prepare(tmp_path, world)
    _registered_recipe(tmp_path, world, strata=('support_bin', 'cohort'))
    monkeypatch.setattr(m, 'completed', lambda *a: True)
    _rebound(monkeypatch, tmp_path)
    _write_predictions(receipt['fits'])
    with pytest.raises(ValueError, match='strata'):
        m.prepare_analysis(tmp_path)


def test_analysis_refuses_mismatched_registered_forecasts(tmp_path, world, monkeypatch):
    receipt = _prepare(tmp_path, world)
    recipe = _registered_recipe(tmp_path, world)
    recipe['artifacts'][0]['path'] = '/elsewhere.parquet'
    (tmp_path/'analyses/paper_registered_01/analysis.yaml').write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(m, 'completed', lambda *a: True)
    _rebound(monkeypatch, tmp_path)
    _write_predictions(receipt['fits'])
    with pytest.raises(ValueError, match='different'):
        m.prepare_analysis(tmp_path)


# ── Packaging ─────────────────────────────────────────────────────────────

def _fake_results(tmp_path, header='contrast,metric,estimate'):
    results = tmp_path/'national20_check/analysis_core/results'
    results.mkdir(parents=True)
    (results/'analysis_manifest.json').write_text('{}')
    (results/'effect_summaries.csv').write_text(header + '\n')
    (results/'calibration_summary.csv').write_text(
        'status,model,split,seed,cohort,outcome,horizon_days,calibration_slope,observed_expected_ratio\n'
        'estimated,J_E_epoch20,held_out,42,a,o,365,0.9,1.1\nestimated,J_E,held_out,42,a,o,365,1.0,1.0\n')
    for name in ('contrasts.yaml', 'preparation.yaml'):
        (results.parent/name).write_text(yaml.safe_dump(dict(x=1)))
    return results


def test_package_refuses_before_results_and_on_patient_columns(tmp_path, world):
    _prepare(tmp_path, world)
    with pytest.raises(ValueError, match='not complete'):
        m.package(tmp_path)
    _fake_results(tmp_path, header='subject_id,estimate')
    with pytest.raises(ValueError, match='Patient column'):
        m.package(tmp_path)
    assert not (tmp_path/'national20_check/download_national20_check.zip').exists()


def test_package_writes_an_audited_aggregate_archive(tmp_path, world, monkeypatch):
    _prepare(tmp_path, world)
    results = _fake_results(tmp_path)
    table = m.calibration_by_horizon(results, m.CALIBRATION_PAIRS)
    assert set(table.horizon_days) == {0, 365}
    assert table.median_paired_difference_calibration_slope.iloc[0] == pytest.approx(-0.1)
    target = m.package(tmp_path)
    with ZipFile(target) as archive:
        names = set(archive.namelist())
    assert 'national20_check/core/effect_summaries.csv' in names
    assert 'national20_check/core/national20_calibration_by_horizon.csv' in names
    assert 'national20_check/manifest.json' in names and 'national20_check/inventory.json' in names
    assert not any(n.endswith(('.yaml', '.ckpt', '.parquet', '.pt')) for n in names)
