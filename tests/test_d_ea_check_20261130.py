import pytest
import yaml

from opera.run import d_ea_check_20261130 as m
from opera.run.finish_figure_inputs import sha
from opera.run.prepare_paper_run_bundle import write_bundle

OUTCOMES = ('death', 'sepsis', 'lymphocytosis')


def joint(root, family, rate):
    checkpoint = 'cohort/pretraining/version_0/epoch_010.ckpt' if family == 'cohort' else 'adapted/pretraining/version_0/epoch_010.ckpt'
    return dict(
        seed=42, dapt_ckpt=str(root/checkpoint),
        supervision_factorial=dict(regime='J', fine_cohort=None, outcome=None, budget='equal_epochs'),
        model=dict(freeze_encoder=False),
        training=dict(learning_rate=.0005, encoder_lr_multiplier=rate, epochs=30),
        outcomes={o: dict(code=o) for o in OUTCOMES},
        cohorts={'CLL': dict(data_dir='x'), 'MM': dict(data_dir='y', exclude_outcomes=['lymphocytosis'])},
        cross_outcome=dict(aggregation='endpoint_group_macro',
                           endpoint_groups={'course': ['death'], 'infection': ['sepsis'], 'lymph': ['lymphocytosis']},
                           outcome_families={'fatal': ['death'], 'nonfatal': ['sepsis', 'lymphocytosis']}),
        cutoff_recovery=dict(exclusive_cutoff='2022-01-01', expected_epochs=10, export_embeddings=True))


def registered_queue(root, tamper=None):
    """Synthetic corrected queue: cohort J_L, its D_L fits, and the adapted J_EA."""
    j_l, j_ea = joint(root, 'cohort', .05), joint(root, 'adapted', .1)
    entries = [dict(name='J_L', origin='L', phase='supervision', seed=42, condition={}, config=j_l,
                    recovery_models=['J_L']),
               dict(name='J_EA', origin='EA', phase='supervision', seed=42, condition={}, config=j_ea,
                    recovery_models=['J_EA'])]
    for outcome in OUTCOMES:
        config = m.narrow_to_outcome(j_l, outcome)
        if tamper and outcome == 'sepsis':
            tamper(config)
        entries.append(dict(name=f'D_L_{outcome}', origin='L', phase='supervision', seed=42, condition={},
                            config=config, recovery_models=['D_L']))
    bundle = root/'bundles/registered'
    manifest = write_bundle(entries, bundle, provenance={})
    jobs = {row['name']: dict(row=row, models=row['recovery_models'], pretraining_epochs=10, priority=0,
                              family='adapted' if row['origin'] == 'EA' else 'cohort',
                              splits=['held_out', 'tuning'], removal_splits=[])
            for row in manifest['runs']}
    (root/'queue_plan.yaml').write_text(yaml.safe_dump(dict(
        bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'), jobs=jobs)))


def test_narrowing_keeps_only_the_outcome_and_its_diseases(tmp_path):
    config = m.narrow_to_outcome(joint(tmp_path, 'adapted', .1), 'lymphocytosis')
    assert list(config['outcomes']) == ['lymphocytosis']
    assert list(config['cohorts']) == ['CLL']  # MM excludes lymphocytosis
    assert config['cross_outcome']['endpoint_groups'] == {'lymph': ['lymphocytosis']}
    assert config['supervision_factorial']['regime'] == 'D'
    assert config['cutoff_recovery']['export_embeddings'] is False
    assert config['training']['encoder_lr_multiplier'] == .1 and config['dapt_ckpt'].endswith('adapted/pretraining/version_0/epoch_010.ckpt')


def test_prepare_clones_j_ea_once_per_outcome_changing_only_outcome_selection(tmp_path):
    registered_queue(tmp_path)
    frozen = (tmp_path/'queue_plan.yaml').read_bytes()
    receipt = m.prepare(tmp_path)
    assert (tmp_path/'queue_plan.yaml').read_bytes() == frozen
    assert sorted(f['outcome'] for f in receipt['fits']) == sorted(OUTCOMES)
    plan = yaml.safe_load((tmp_path/'queue_plan.yaml').read_text())
    source = yaml.safe_load((tmp_path/'bundles/registered'/plan['jobs']['J_EA']['row']['config_path']).read_text())
    for fit_ in receipt['fits']:
        _, job, config = m.fit_details(receipt, fit_)
        assert not m.outside_allowed(m.changed_paths(source, config))
        assert list(config['outcomes']) == [fit_['outcome']]
        assert config['training'] == source['training'] and config['dapt_ckpt'] == source['dapt_ckpt']
        assert job['models'] == [m.ALIAS] and job['splits'] == ['held_out', 'tuning']
    assert m.prepare(tmp_path) == receipt  # idempotent; immutable writes accept identical content
    assert m.status(tmp_path)['counts'] == {'waiting_for_encoder': len(OUTCOMES)}


def test_prepare_refuses_when_registered_d_l_differs_beyond_outcome_selection(tmp_path):
    registered_queue(tmp_path, tamper=lambda c: c['training'].update(epochs=20))
    with pytest.raises(ValueError, match='beyond outcome'):
        m.prepare(tmp_path)


def test_contrasts():
    contrasts = m.contrast_family()
    assert contrasts['D_EA_VS_XP'] == 'gain(D_EA,XP)' and contrasts['P4_EA'] == 'gain(J_EA,D_EA)'
    assert contrasts['P4'] == 'gain(J_L,D_L)' and contrasts['EXT_R_EA_VS_XP'] == 'gain(R_EA,XP)'
