import numpy as np
import pandas as pd
from scripts.audit_pretraining_cutoffs import sequence_dates


def test_stored_date_audit_distinguishes_pretruncated_and_later_records():
    boundary=float((pd.Timestamp('2022-01-01')-pd.Timestamp('1970-01-01')).total_seconds()/3600)
    pool=[dict(subject_id=1,abspos=np.array([boundary-10,boundary-1])),
          dict(subject_id=2,abspos=np.array([boundary,boundary+10])),
          dict(subject_id=3,abspos=np.array([boundary+100]))]
    result=sequence_dates(pool,{'1','2'},boundary)
    assert result['population_patients_in_shard']==2
    assert result['tokens_on_or_after_2022']==2
    assert result['patients_with_tokens_on_or_after_2022']==1
    assert result['latest_stored_date'].startswith('2022-01-01T10:00')
    before=sequence_dates(pool,{'1'},boundary)
    assert before['tokens_on_or_after_2022']==0


def test_window_reconstruction_distinguishes_actual_training_exposure():
    import torch
    from scripts.audit_pretraining_cutoffs import window_counts
    boundary=float((pd.Timestamp('2022-01-01')-pd.Timestamp('1970-01-01')).total_seconds()/3600)
    subject=dict(subject_id=1,code=torch.arange(8),segment=torch.arange(8),
        age=torch.zeros(8),abspos=torch.tensor([boundary-10,boundary-2,boundary-1,boundary,boundary+1,boundary+2,boundary+3,boundary+4],dtype=torch.float64))
    # AR requests max_len+1 from the windowing code to form next-token targets.
    cfg={'training':{'max_len':3,'batch_size':1,'accumulate_grad_batches':2,'truncation_strategy':'all_windows','limit_train_batches':1.}}
    counts=window_counts([subject],{'1'},cfg)
    assert counts['unrestricted']['used_examples_per_epoch']==3
    assert counts['pre2022']['used_examples_per_epoch']==1
    assert counts['unrestricted']['optimizer_steps_per_epoch']==2
    assert counts['pre2022']['optimizer_steps_per_epoch']==1
