import hashlib
import importlib.util
import json
from pathlib import Path

import yaml

spec = importlib.util.spec_from_file_location('find_controls',
    Path(__file__).resolve().parents[1] / 'scripts/find_pretraining_control_results.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_search_checks_flags_and_distinguishes_checkpoint_references(tmp_path):
    bundle = tmp_path / 'bundles/stage1'
    bundle.mkdir(parents=True)
    rows = []
    prefix = 'data/models/daly_care_t100_joined_bins_with_sor_final_v2/pretrain_scaled_time2vec_hidden256/version_0/'
    for origin, flags in [('RI', {'encoder_initialization': 'random'}),
                           ('FZ', {'model': {'freeze_encoder': True}})]:
        path = bundle / f'{origin}.yaml'
        path.write_text(yaml.safe_dump(flags))
        rows.append(dict(name=origin, origin=origin, config_path=path.name,
                         config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), run_directory=origin))
    (bundle / 'bundle.json').write_text(json.dumps({'runs': rows}))
    for name in ['epoch_010.ckpt', 'epoch_020.ckpt', 'best.ckpt']:
        directory = tmp_path / name
        directory.mkdir()
        (directory / 'checkpoint_metadata.json').write_text(json.dumps({'source_checkpoint': prefix + name}))
    private = tmp_path / 'predictions'
    private.mkdir()
    (private / 'checkpoint_metadata.json').write_text('not metadata; must not read')
    result = module.search([tmp_path])
    assert not result['errors']
    assert {r['reference_kind'] for r in result['references']} == {'epoch10', 'epoch20', 'best_epoch_unverified'}
    configs = {r['origin']: r for r in result['controls']}
    assert configs['RI']['encoder_initialization'] == 'random'
    assert configs['FZ']['freeze_encoder'] is True
    assert all(r['config_hash_matches'] for r in result['controls'])


def test_search_reports_truncation(tmp_path):
    (tmp_path / 'config.yaml').write_text('{}')
    (tmp_path / 'hparams.yaml').write_text('{}')
    assert module.search([tmp_path], max_files=1)['truncated']


def test_search_finds_strict_probe_and_head_audit_without_equating_them(tmp_path):
    probe = tmp_path / 'probe'
    probe.mkdir()
    (probe / 'config.yaml').write_text('model:\n  freeze_encoder: true\n  head_type: linear_probe\n')
    audit = tmp_path / 'mechanism'
    audit.mkdir()
    (audit / 'report.json').write_text('{"patient_id": "must not be read"}')
    result = module.search([tmp_path])
    assert result['probe_candidates'][0]['config_path'] == str(probe / 'config.yaml')
    assert result['head_audit_candidates'][0]['path'] == str(audit / 'report.json')
    assert 'patient_id' not in json.dumps(result)


def test_search_finds_renamed_checkpoint_in_models_analysis_and_hidden_hydra(tmp_path):
    for directory in ['models/old_fit/.hydra', 'diagnosis/epoch20_fit/hydra', 'analysis/probe/configs']:
        path = tmp_path / directory
        path.mkdir(parents=True)
        (path / 'experiment.yaml').write_text('dapt_ckpt: /copied_encoder/last.ckpt\n')
    result = module.search([tmp_path])
    assert len(result['references']) == 3
    assert {r['reference_kind'] for r in result['references']} == {'last_epoch_unverified'}
    assert not result['truncated']
