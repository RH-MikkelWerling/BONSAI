import copy
import numpy as np
import pandas as pd
import pytest
from opera.run.prepare_adapted20 import continuation_config
from opera.run.export_outcome_rates_by_year import incidence, summarize


def test_optimizer_resume_preserves_training_and_resolves_architecture():
    source=dict(model={'hidden_size':64},paths={'vocab':'national.pt','initialization_ckpt':'base.ckpt'},
                training={'epochs':10,'learning_rate':.0003,'scheduler_warmup_epochs':.1,'batch_size':1,'accumulate_grad_batches':128})
    original=copy.deepcopy(source)
    cfg,mode=continuation_config(source,{'hidden_size':256},'adapted10.ckpt',optimizer_saved=True)
    assert source==original
    assert cfg['model']['hidden_size']==256
    assert cfg['paths']['initialization_ckpt'] is None
    assert cfg['paths']['ckpt_path']=='adapted10.ckpt'
    assert cfg['training']['epochs']==20
    assert cfg['training']['checkpoint_milestone_epochs']==[15]
    assert cfg['training']['learning_rate']==source['training']['learning_rate']
    assert cfg['training']['scheduler_warmup_epochs']==.1


def test_weights_restart_explicit_offset_and_original_warmup():
    source=dict(model={},paths={'vocab':'national.pt'},training={'epochs':10,'learning_rate':.0003,'scheduler_warmup_epochs':.1})
    cfg,mode=continuation_config(source,{},'adapted10.ckpt',optimizer_saved=False)
    assert cfg['training']['epochs']==10
    assert cfg['training']['checkpoint_milestone_epochs']==[5]
    assert cfg['continuation']['cumulative_epoch_offset']==10
    assert cfg['paths']['initialization_ckpt']=='adapted10.ckpt'
    assert 'weights-only' in mode


def test_incidence_competing_death_is_not_censoring():
    f,lo,hi=incidence([10,20,400,400],[2,1,0,0])
    assert f==pytest.approx(.25)
    assert 0<lo<f<hi<1
    # No censoring before horizon: AJ variance is the binomial variance.
    f,lo,hi=incidence([10]*25+[400]*75,[1]*25+[0]*75)
    se=np.sqrt(.25*.75/100)/(.25*.75)
    assert lo==pytest.approx(1/(1+np.exp(-(np.log(.25/.75)-1.959963984540054*se))))


def test_early_censoring_retained_and_ties_share_risk_set():
    f,_,_=incidence([5,10,10,400],[0,1,2,0])
    assert f==pytest.approx(1/3)
    with pytest.raises(ValueError):incidence([-1],[1])


def test_small_event_cell_suppresses_all_measures():
    frame=pd.DataFrame(dict(outcome=['x']*10,index_year=[2022]*10,time_days=[5]*4+[400]*6,event=[1]*4+[0]*6))
    row=summarize(frame,['outcome','index_year']).iloc[0]
    assert row.suppressed
    assert pd.isna(row.n_patients) and pd.isna(row.incidence_365d)


def test_epoch20_comparisons_keep_frozen_support_and_both_splits(tmp_path, monkeypatch):
    from tests.test_finish_figure_pretraining_controls import inventory
    from opera.run.finish_figure_comparisons import prepare
    import opera.run.epoch20_artifacts as module
    import yaml
    inventory(tmp_path,['J_L','J_E','J_EA'])
    def artifacts(root, ref, alias):
        return [{**ref,'model':alias,'split':split} for split in ['tuning','held_out']]
    monkeypatch.setattr(module,'verified_artifacts',artifacts)
    output=tmp_path/'matched'
    report=prepare(tmp_path,output,'epoch20')
    assert len(report['contrasts'])==3
    cfg=yaml.safe_load((output/'analysis.yaml').read_text())
    assert cfg['effect_summary_stable_cells_only'] is True
    assert cfg['cell_summary_strata']==['support_bin','cohort','horizon_days']
    assert {a['split'] for a in cfg['artifacts'] if a['model']=='J_L_epoch20'}=={'held_out','tuning'}


def test_incidence_does_not_extrapolate_past_last_censor():
    assert np.isnan(incidence([10,20],[1,0])[0])
    assert incidence([10,20],[1,2])[0]==pytest.approx(.5)


def test_yearly_export_packages_only_aggregates_and_flags_raw_source_gaps(tmp_path, monkeypatch):
    import json
    from zipfile import ZipFile
    import opera.run.export_outcome_rates_by_year as module
    bundle=tmp_path/'bundle';bundle.mkdir();(bundle/'bundle.json').write_text('{}')
    metadata=tmp_path/'metadata.parquet';metadata.write_bytes(b'not read by mocked frozen loader')
    def frozen(*args):
        for i in range(69):
            yield pd.DataFrame(dict(subject_id=[str(j) for j in range(10)],outcome=[f'endpoint_{i}']*10,
                                   index_year=[2022]*10,region=['North']*10,
                                   time_days=[5]*5+[400]*5,event=[1]*5+[0]*5))
    monkeypatch.setattr(module,'frozen_outcomes',frozen)
    output=tmp_path/'output';module.run(bundle,metadata,output)
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['outcomes']==69 and manifest['status']=='complete_with_gaps'
    with ZipFile(output/'download_outcome_rates_by_year.zip') as z:
        assert set(z.namelist())=={'outcome_rates_by_index_year.csv','manifest.json'}
        assert 'subject_id' not in z.read('outcome_rates_by_index_year.csv').decode().splitlines()[0]


def test_new_epoch20_predictions_require_exact_checkpoint_and_file_receipts(tmp_path, monkeypatch):
    import json
    import hashlib
    import bonsai.functional.checkpointing as checkpointing
    from opera.run.epoch20_artifacts import verified_artifacts
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    bundle=tmp_path/'bundle';bundle.mkdir()
    config=bundle/'joint.yaml';config.write_text('seed: 42\n')
    row={'run_directory':'L/run','config_path':'joint.yaml','config_sha256':sha(config)}
    (bundle/'bundle.json').write_text(json.dumps({'runs':[row]}))
    monkeypatch.setattr(checkpointing,'verified_training_selection',lambda run:{'best_checkpoint_sha256':'selected'})
    for split in ['tuning','held_out']:
        directory=tmp_path/'predictions/L/run'/split;directory.mkdir(parents=True)
        prediction=directory/'direct_cr_predictions.parquet';prediction.write_bytes(b'fake predicted bytes')
        marker=dict(inputs=dict(config_sha256=sha(config),checkpoint_sha256='selected',split=split),prediction_sha256=sha(prediction))
        (directory/'evaluation_complete.json').write_text(json.dumps(marker))
    records=verified_artifacts(tmp_path,{'model':'J_L','data_contract':'frozen'},'J_L_epoch20')
    assert {a['split'] for a in records}=={'tuning','held_out'}
    assert all(a['model']=='J_L_epoch20' and a['data_contract']=='frozen' for a in records)
    (tmp_path/'predictions/L/run/held_out/direct_cr_predictions.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Unverified'):
        verified_artifacts(tmp_path,{'model':'J_L'},'J_L_epoch20')


@pytest.mark.parametrize('source_ids', [['1','2'], [1.,2.], [1,2]])
def test_frozen_labels_match_text_parquet_ids_to_numeric_population_ids(tmp_path, source_ids):
    import json,hashlib,yaml
    from opera.run.export_outcome_rates_by_year import frozen_outcomes
    data=tmp_path/'data';(data/'outcomes').mkdir(parents=True)
    pd.DataFrame({'subject_id':[1,2]}).to_csv(data/'population_full.csv',index=False)
    pd.DataFrame(dict(subject_id=source_ids,split=['train','held_out'],
        index_date=pd.to_datetime(['2020-01-01']*2),censor_date=pd.to_datetime(['2022-01-01']*2),
        outcome_date=pd.to_datetime(['2020-02-01',None]))).to_parquet(data/'outcomes/os.parquet')
    metadata=tmp_path/'metadata.parquet'
    pd.DataFrame(dict(subject_id=[1,2],split=['train','held_out'],predominant_region=['North','North'])).to_parquet(metadata)
    bundle=tmp_path/'bundle';bundle.mkdir();config=bundle/'joint.yaml'
    config.write_text(yaml.safe_dump(dict(cohorts={'DLBCL':{'data_dir':str(data)}},
        outcomes={'overall_survival':{'outcome_file':'os.parquet','n_hours_start_include':0}})))
    (bundle/'bundle.json').write_text(json.dumps({'runs':[dict(name='seed42/EA/J',config_path='joint.yaml',
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())]}))
    frames=list(frozen_outcomes(bundle,metadata,{'overall_survival'}))
    assert len(frames)==1 and set(frames[0].subject_id)=={'1','2'}
    assert frames[0].event.tolist()==[1,0]


def test_patient_id_normalization_is_exact_and_rejects_rounded_float_ids():
    from opera.run.export_outcome_rates_by_year import canonical_patient_ids
    assert canonical_patient_ids(pd.Series([123.,123,'123.0','00123'],dtype=object)).tolist()==['123']*4
    assert canonical_patient_ids(pd.Series(['9007199254740993'])).iloc[0]=='9007199254740993'
    for bad in [np.nan,True,1.5,float(2**53)]:
        with pytest.raises(ValueError):canonical_patient_ids(pd.Series([bad]))
