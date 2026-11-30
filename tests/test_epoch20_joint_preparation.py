import copy
import hashlib
import json
from pathlib import Path
import pytest
import yaml
from opera.run import prepare_epoch20_joint_finetune as m


def config():
    return dict(seed=42, supervision_factorial={'regime': 'J'}, model={'freeze_encoder': False},
                dapt_ckpt='/original/epoch_010.ckpt', paths={'vocabulary': '/same/vocab.pt'},
                training={'learning_rate': .0005, 'encoder_lr_multiplier': .05,
                          'epochs': 30, 'early_stopping_patience': 5})


def test_only_initialization_changes_and_original_is_untouched(tmp_path):
    source = config(); before = copy.deepcopy(source)
    result = m.clone_joint_config(source, tmp_path / 'last.ckpt')
    assert source == before
    assert {k for k in result if result[k] != source[k]} == {'dapt_ckpt'}
    assert result['training'] == source['training']
    for field, value in [('model', {'freeze_encoder': True}), ('encoder_initialization', 'random')]:
        bad = copy.deepcopy(source); bad[field] = value
        with pytest.raises(ValueError): m.clone_joint_config(bad, tmp_path / 'last.ckpt')


def test_preparation_is_isolated_verified_and_resumable(tmp_path, monkeypatch):
    source = tmp_path / 'paper/bundles/stage1'; source.mkdir(parents=True)
    path = source / 'joint.yaml'; path.write_text(yaml.safe_dump(config()))
    row = {'name': 'seed42/L/J_all_diseases_all_outcomes', 'config_path': path.name,
           'config_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'run_directory': 'L/seed42/reference'}
    (source / 'bundle.json').write_text(json.dumps({'runs': [row]}))
    def checkpoint(path):
        first = Path(path).name == 'epoch_010.ckpt'
        return dict(path=str(path), completed_epochs=10 if first else 20,
                    global_step=7060 if first else 14120, sha256=m.EPOCH10_SHA if first else m.EPOCH20_SHA)
    monkeypatch.setattr(m, 'checkpoint_record', checkpoint)
    monkeypatch.setattr(m, 'reference_selection', lambda run: {'best_checkpoint_sha256': 'reference'})
    output = tmp_path / 'epoch20'
    report = m.prepare(source, output, tmp_path / 'last.ckpt')
    assert report['allowed_scientific_changes'] == ['dapt_ckpt']
    assert report['encoder20']['completed_epochs'] == 20
    before = (output / 'preparation.json').read_bytes()
    m.prepare(source, output, tmp_path / 'last.ckpt')
    assert (output / 'preparation.json').read_bytes() == before
    bundle = json.loads((output / 'bundle/bundle.json').read_text())
    new = yaml.safe_load((output / 'bundle' / bundle['runs'][0]['config_path']).read_text())
    assert new['training'] == config()['training']
    assert new['dapt_ckpt'] == str((tmp_path / 'last.ckpt').resolve())
    assert not (output / 'neural_runs').exists()  # preparation never launches training
    path.write_text('changed')
    with pytest.raises(ValueError, match='reference config hash'):
        m.prepare(source, output, tmp_path / 'last.ckpt')


def test_wrong_upstream_checkpoint_is_rejected(tmp_path, monkeypatch):
    source = tmp_path / 'paper/bundles/stage1'; source.mkdir(parents=True)
    path = source / 'joint.yaml'; path.write_text(yaml.safe_dump(config()))
    (source / 'bundle.json').write_text(json.dumps({'runs': [{
        'name': 'seed42/L/J_all_diseases_all_outcomes', 'config_path': path.name,
        'config_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'run_directory': 'L/reference'}]}))
    monkeypatch.setattr(m, 'checkpoint_record', lambda path: {'sha256': 'wrong', 'completed_epochs': 20})
    with pytest.raises(ValueError, match='epoch10'):
        m.prepare(source, tmp_path / 'new', tmp_path / 'last.ckpt')
    assert not (tmp_path / 'new').exists()
