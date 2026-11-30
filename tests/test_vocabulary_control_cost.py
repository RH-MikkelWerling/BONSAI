import pytest
from opera.run.estimate_vocabulary_control import cost_report


def test_updated_j3_cost_includes_twenty_epochs_and_both_joint_fits():
    report=cost_report({'training_tokens_seen':1000,'global_step':20},3.,2.)
    assert report['nominal_pretraining_epochs']==20
    assert report['retained_checkpoints']==[10,20]
    assert report['joint_finetunes']==2
    assert report['estimated_gpu_hours']==10
    assert report['reference_equivalent_token_budget']==2000
    assert report['reference_equivalent_step_budget']==40
    assert len(report['matched_contrasts'])==5


def test_no_gpu_hour_estimate_is_fabricated_without_measurements():
    report=cost_report({})
    assert report['estimated_gpu_hours'] is None
    assert report['reference_equivalent_token_budget'] is None
    assert len(report['missing_cost_inputs'])==2
    with pytest.raises(ValueError):cost_report({},-1,2)
