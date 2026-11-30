from datetime import datetime
from types import SimpleNamespace

import pytest
import torch

from bonsai.functional.features import compute_abspos
from bonsai.functional.pretraining_cutoff_audit import audit_datamodule, audit_dataset
from bonsai.modules.datasets.PretrainDataset import ARPretrainDataset
from opera.run.prepare_cutoff_recovery import CUTOFF, corrected_config, replacement


def dataset(subject_id=1, cutoff=CUTOFF):
    boundary = float(compute_abspos(datetime(2022, 1, 1)))
    raw = dict(subject_id=subject_id, code=torch.tensor([1, 2, 3, 4]),
               abspos=torch.tensor([boundary-3, boundary-2, boundary, boundary+1], dtype=torch.float64),
               segment=torch.arange(4), age=torch.zeros(4))
    return ARPretrainDataset([raw], 8, 0, cutoff_date=cutoff)


def test_actual_ar_inputs_and_targets_exclude_boundary_and_later():
    data = dataset()
    report, _ = audit_dataset(data)
    assert report['retained_tokens'] == 2
    assert report['removed_tokens'] == 2
    assert data[0]['code'].tolist() == [1]
    assert data[0]['target'].tolist() == [2]
    data.cutoff_date = None
    with pytest.raises(ValueError, match='window'):
        data[0]


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_exact_calendar_cutoff_excludes_midnight_and_float32_rounding(dtype):
    # Legacy compute_abspos(datetime) returns 455832.007111..., whereas
    # float32 sequence storage can represent midnight as 455832.0. A strict
    # Jan-1 cutoff must exclude that token, regardless of NumPy scalar rules.
    boundary = (datetime(2022, 1, 1)-datetime(1970, 1, 1)).total_seconds()/3600
    raw = dict(subject_id=1, code=torch.tensor([1, 2, 3, 4, 5]),
               abspos=torch.tensor([boundary-2, boundary-1, boundary, boundary, boundary+1], dtype=dtype),
               segment=torch.arange(5), age=torch.zeros(5))
    data = ARPretrainDataset([raw], 8, 0, cutoff_date=CUTOFF, truncation_strategy='all_windows')
    assert data.cutoff_date == boundary == 455832.0
    report, _ = audit_dataset(data)
    assert report['retained_tokens'] == 2 and report['removed_tokens'] == 3
    assert data[0]['code'].tolist() == [1]
    assert data[0]['target'].tolist() == [2]
    assert len(raw['code']) == 5


def test_audit_rejects_null_cutoff_and_split_overlap(tmp_path):
    with pytest.raises(ValueError, match='exclusive'):
        audit_dataset(dataset(cutoff=None))
    with pytest.raises(ValueError, match='overlap'):
        audit_datamodule(SimpleNamespace(train_dataset=dataset(), val_dataset=dataset()), tmp_path/'audit.json')
    assert not (tmp_path/'audit.json').exists()
    report = audit_datamodule(SimpleNamespace(train_dataset=dataset(), val_dataset=dataset(2)), tmp_path/'audit.json')
    assert report['status'] == 'passed'


def test_fresh_initialization_and_settings_preserved():
    source = dict(paths=dict(ckpt_path='bad', initialization_ckpt='old', initialization_vocab='v'),
                  model=dict(hidden_size=123), training=dict(learning_rate=.001, cutoff_date=None))
    cfg = corrected_config(source, dict(hidden_size=256), adapted=False)
    assert cfg['paths']['initialization_ckpt'] is None
    assert cfg['paths']['ckpt_path'] is None
    assert cfg['training']['cutoff_date'] == CUTOFF
    assert cfg['training']['learning_rate'] == .001
    assert cfg['training']['checkpoint_milestone_epochs'] == [10]
    assert source['training']['cutoff_date'] is None
    adapted = corrected_config(source, dict(hidden_size=256), adapted=True)
    assert adapted['paths']['initialization_ckpt'] == 'old'
    assert adapted['training']['epochs'] == 20
    assert adapted['training']['checkpoint_milestone_epochs'] == [10]


def test_replacement_isolates_outputs_and_blocks_old_supervised_dependencies(tmp_path):
    cfg = dict(dapt_ckpt='/old/pretrain_scaled_time2vec_hidden256/version_0/epoch_010.ckpt',
               training=dict(encoder_lr_multiplier=.05))
    new, family = replacement(cfg, tmp_path)
    assert family == 'cohort'
    assert new['training'] == cfg['training']
    assert new['dapt_ckpt'] == str(tmp_path/'cohort/pretraining/version_0/epoch_010.ckpt')
    adapted, family = replacement(dict(cfg, dapt_ckpt='/old/external_dapt/version_0/last.ckpt'), tmp_path)
    assert family == 'adapted'
    assert adapted['dapt_ckpt'] == str(tmp_path/'adapted/pretraining/version_0/epoch_010.ckpt')
    assert adapted['cutoff_recovery']['expected_epochs'] == 10
    assert replacement(dict(cfg, encoder_initialization='random'), tmp_path)[0] is None
    with pytest.raises(ValueError, match='dependency'):
        replacement(dict(cfg, source_opera_ckpt='/old/supervised.ckpt'), tmp_path)


def test_recovery_bundle_preserves_settings_and_is_repeatable(tmp_path, monkeypatch):
    from opera.run.prepare_paper_run_bundle import write_bundle
    from opera.run.prepare_cutoff_recovery import prepare_bundle
    monkeypatch.setattr('opera.run.prepare_cutoff_recovery.verify_affected_checkpoint', lambda path, family: None)
    source = tmp_path/'original'
    cfg = dict(dapt_ckpt='/old/pretrain_scaled_time2vec_hidden256/version_0/epoch_010.ckpt',
               supervision_factorial=dict(regime='J'), training=dict(learning_rate=.001),
               seed=42, paths=dict(vocabulary='/old/vocab.pt'))
    write_bundle([dict(name='seed42/L/J', phase='supervision', origin='L', seed=42,
                       condition={}, config=cfg)], source, provenance={})
    output = tmp_path/'recovery/bundles/core'
    report = prepare_bundle(source, output, tmp_path/'recovery', ['supervision'])
    import yaml
    row, = report['runs']
    new = yaml.safe_load((output/row['config_path']).read_text())
    assert new['training'] == cfg['training']
    assert new['paths'] == cfg['paths']
    assert new['cutoff_recovery']['expected_epochs'] == 10
    assert report == prepare_bundle(source, output, tmp_path/'recovery', ['supervision'])


def test_downstream_refuses_unmarked_checkpoint_and_unfinished_epoch(tmp_path):
    import json
    from opera.run.run_paper_queue import audit_encoder
    path = tmp_path/'epoch_010.ckpt'
    cfg = dict(dapt_ckpt=str(path), paths=dict(vocabulary=str(tmp_path/'vocab.pt')),
               cutoff_recovery=dict(exclusive_cutoff='2022-01-01', expected_epochs=10))
    (tmp_path/'cutoff_audit.json').write_text(json.dumps(dict(status='passed', exclusive_cutoff='2022-01-01')))
    torch.save(dict(epoch=9, hyper_parameters=dict(checkpoint_metadata={})), path)
    with pytest.raises(ValueError, match='cutoff provenance'):
        audit_encoder(cfg, 'L')
    torch.save(dict(epoch=8, hyper_parameters=dict(checkpoint_metadata=dict(recovery_exclusive_cutoff='2022-01-01'))), path)
    with pytest.raises(ValueError, match='required epoch'):
        audit_encoder(cfg, 'L')
