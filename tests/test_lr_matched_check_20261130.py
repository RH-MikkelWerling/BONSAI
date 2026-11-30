import pytest
import yaml

from opera.run import lr_matched_check_20261130 as m
from opera.run.finish_figure_inputs import sha
from opera.run.prepare_paper_run_bundle import write_bundle


def registered_queue(root, rate=.05):
    """Synthetic corrected queue: cohort J_L and J_OA_OWN_L at the registered encoder rate."""
    entries = []
    for model in ('J_L', 'J_OA_OWN_L'):
        opera = model == 'J_OA_OWN_L'
        config = dict(seed=42, supervision_factorial=dict(regime='J'), model=dict(freeze_encoder=False),
                      training=dict(learning_rate=.0005, encoder_lr_multiplier=rate, epochs=30,
                                    eval_monitor_metric='val/cr_horizon_bce_endpoint_group_macro'),
                      competing_risk=dict(objective='horizon_bce',
                                          readout_mode='outcome_attention' if opera else 'shared'),
                      dapt_ckpt=str(root/'cohort/pretraining/version_0/epoch_010.ckpt'),
                      cutoff_recovery=dict(exclusive_cutoff='2022-01-01', expected_epochs=10))
        entries.append(dict(name=model, origin='L', phase='supervision', seed=42, condition={},
                            config=config, recovery_models=[model]))
    bundle = root/'bundles/registered'
    manifest = write_bundle(entries, bundle, provenance={})
    jobs = {row['name']: dict(row=row, models=[row['name']], family='cohort', pretraining_epochs=10,
                              priority=0, splits=['held_out', 'tuning'], removal_splits=[])
            for row in manifest['runs']}
    (root/'queue_plan.yaml').write_text(yaml.safe_dump(dict(
        bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'), jobs=jobs)))


def test_prepare_clones_both_cohort_fits_changing_only_the_encoder_rate(tmp_path):
    registered_queue(tmp_path)
    frozen = (tmp_path/'queue_plan.yaml').read_bytes()
    receipt = m.prepare(tmp_path)
    assert (tmp_path/'queue_plan.yaml').read_bytes() == frozen
    assert {f['model']: f['reference_model'] for f in receipt['fits']} == m.FITS
    plan = yaml.safe_load((tmp_path/'queue_plan.yaml').read_text())
    for fit_ in receipt['fits']:
        _, job, config = m.fit_details(receipt, fit_)
        source = yaml.safe_load((tmp_path/'bundles/registered'/plan['jobs'][fit_['reference_model']]['row']['config_path']).read_text())
        assert m.changed_paths(source, config) == {m.CHANGE}
        assert config['training']['encoder_lr_multiplier'] == m.MATCHED_RATE
        assert job['models'] == [fit_['model']] and job['splits'] == ['held_out', 'tuning']
    assert m.prepare(tmp_path) == receipt  # idempotent; immutable writes accept identical content
    assert m.status(tmp_path)['fits'] == {k: 'waiting_for_encoder' for k in m.FITS}


def test_prepare_refuses_a_cohort_recipe_not_at_the_registered_rate(tmp_path):
    registered_queue(tmp_path, rate=.1)
    with pytest.raises(ValueError, match='expected encoder_lr_multiplier'):
        m.prepare(tmp_path)


def test_contrasts_mirror_the_registered_cross_family_comparisons():
    contrasts = m.contrast_family(('J_EA_F10',))
    assert contrasts['E1_MATCHED'] == 'gain(J_E,J_L_LR01)' and contrasts['E1'] == 'gain(J_E,J_L)'
    assert contrasts['E2_MATCHED'] == 'gain(R_E,J_OA_OWN_L_LR01)'
    assert contrasts['FD10_MATCHED'] == 'gain(J_EA_F10,J_L_LR01)'
