import copy
import json
import hashlib
import numpy as np
import pandas as pd
import pytest
import yaml
import torch
from opera.run.prepare_vocabulary_control import clone_pretraining,clone_joint,audit_sources


def config():
    return dict(seed=42,model={'hidden_size':64},paths={'vocab':'local.pt','population':'local.csv',
        'train_split':'local_train.pt','val_split':'local_val.pt','initialization_ckpt':'DO_NOT_INHERIT'},
        training={'epochs':20,'cutoff_date':{'year':2022,'month':1,'day':1},'learning_rate':.0003,
                  'batch_size':1,'accumulate_grad_batches':128,'scheduler_warmup_epochs':.1})


def test_scratch_configuration_retains_training_and_clears_every_weight_source():
    local=config();before=copy.deepcopy(local);national=config();national['paths'].update(vocab='national.pt',train_split='national_train.pt',val_split='national_val.pt')
    cfg=clone_pretraining(local,national,{'hidden_size':256,'num_layers':4})
    assert local==before
    assert cfg['paths']['initialization_ckpt'] is None and cfg['paths']['ckpt_path'] is None
    assert cfg['paths']['vocab']=='national.pt'
    assert cfg['paths']['population']==local['paths']['population']
    assert cfg['training']['learning_rate']==.0003
    assert cfg['training']['checkpoint_milestone_epochs']==[10]
    assert cfg['training']['export_epoch_counters'] is True
    assert cfg['model']['hidden_size']==256
    assert cfg['training']['epochs']==20


def test_joint_retains_cohort_lr_and_labels_but_uses_compatible_vocabulary(tmp_path):
    local=dict(seed=42,supervision_factorial={'regime':'J'},model={'head_mode':'linear'},dapt_ckpt='old',
        paths={'vocabulary':'local.pt','resume_ckpt':None},training={'encoder_lr_multiplier':.05},
        cohorts={'DLBCL':{'data_dir':'OLD_LABELS','subject_data_paths':['old.pt'],'population_file':'old.csv'}})
    national=copy.deepcopy(local);national['training']['encoder_lr_multiplier']=.1
    national['paths']['vocabulary']='national.pt';national['cohorts']['DLBCL']['subject_data_paths']=['national.pt']
    cfg=clone_joint(local,national,tmp_path/'NV10.ckpt')
    assert cfg['training']==local['training'] and cfg['training']['encoder_lr_multiplier']==.05
    assert cfg['cohorts']['DLBCL']['data_dir']=='OLD_LABELS'
    assert cfg['cohorts']['DLBCL']['population_file']=='old.csv'
    assert cfg['cohorts']['DLBCL']['subject_data_paths']==['national.pt']
    assert cfg['paths']['vocabulary']=='national.pt'


def sources(tmp_path):
    local=config();national=config()
    population=tmp_path/'population.csv';pd.DataFrame({'subject_id':[1,2]}).to_csv(population,index=False)
    for label,cfg in [('local',local),('national',national)]:
        vocab=tmp_path/f'{label}_vocab.pt';torch.save({'[PAD]':0,'A':1,'B':2,'UNSEEN':3},vocab)
        cfg['paths']['vocab']=str(vocab);cfg['paths']['population']=str(population)
        for split,subject_id in [('train_split',1),('val_split',2)]:
            path=tmp_path/f'{label}_{split}.pt'
            torch.save([dict(subject_id=subject_id,code=torch.tensor([1,2]),abspos=torch.tensor([100.,200.]))],path)
            cfg['paths'][split]=str(path)
    return local,national


def test_preflight_verifies_roster_split_cutoff_and_reports_unseen_tokens(tmp_path):
    local,national=sources(tmp_path)
    result=audit_sources(local,national,2)
    assert result['population_patients']==2
    assert result['clinical_token_share_unseen_in_training']==pytest.approx(1/3)
    assert result['splits']['train_split']['eligible_tokens']==2


def test_preflight_rejects_records_that_differ_beyond_tokenization(tmp_path):
    local,national=sources(tmp_path)
    torch.save([dict(subject_id=1,code=torch.tensor([1,2]),abspos=torch.tensor([100.,201.]))],national['paths']['train_split'])
    with pytest.raises(ValueError,match='different pre-cutoff event-time'):
        audit_sources(local,national,2)
    with pytest.raises(ValueError,match='Population mismatch'):
        audit_sources(local,national,3)


def test_matched_vocab_contrasts_include_all_five_and_require_both_nv_arms(tmp_path,monkeypatch):
    from tests.test_finish_figure_pretraining_controls import inventory
    from opera.run.finish_figure_comparisons import prepare
    import opera.run.epoch20_artifacts as module
    inventory(tmp_path,['J_L','J_E','J_EA'])
    def artifacts(root,reference,alias):
        return [{**reference,'model':alias,'split':split} for split in ['held_out','tuning']]
    monkeypatch.setattr(module,'verified_artifacts',artifacts)
    output=tmp_path/'matched';report=prepare(tmp_path,output,'vocab_control')
    assert len(report['contrasts'])==5 and not report['missing_contrasts']
    assert {'J_NV10','J_NV20','J_L_epoch20'}<=set(report['models'])
    config=yaml.safe_load((output/'analysis.yaml').read_text())
    assert config['effect_summary_stable_cells_only'] is True


def test_epoch_counters_report_actual_increments_after_resume():
    from types import SimpleNamespace
    from opera.run.vocabulary_control_callbacks import EpochTrainingCounters
    saved=[]
    logger=SimpleNamespace(log_metrics=lambda metrics,step:saved.append((metrics,step)))
    trainer=SimpleNamespace(global_step=7060,current_epoch=10,loggers=[logger])
    model=SimpleNamespace(training_tokens_seen=torch.tensor(1000),training_examples_seen=torch.tensor(50))
    callback=EpochTrainingCounters();callback.on_train_epoch_start(trainer,model)
    model.training_tokens_seen.add_(123);model.training_examples_seen.add_(7);trainer.global_step+=3
    callback.on_train_epoch_end(trainer,model)
    row,step=saved[0]
    assert row['completed_epoch']==11
    assert row['audit/tokens_this_epoch']==123
    assert row['audit/examples_this_epoch']==7
    assert row['audit/optimizer_steps_this_epoch']==3
    assert row['audit/tokens_cumulative']==1123


def test_full_preparation_writes_isolated_config_and_reuses_verified_audit(tmp_path,monkeypatch):
    from opera.run.prepare_vocabulary_control import prepare
    import bonsai.functional.checkpointing as checkpointing
    local,national=sources(tmp_path)
    pretrained=tmp_path/'local_pretraining';(pretrained/'hydra').mkdir(parents=True)
    checkpoint=pretrained/'version_0/epoch_010.ckpt';checkpoint.parent.mkdir()
    torch.save({'hyper_parameters':{}},checkpoint)
    (pretrained/'hydra/config.yaml').write_text(yaml.safe_dump(local))
    root=tmp_path/'national';(root/'external_dapt/hydra').mkdir(parents=True)
    (root/'external_dapt/hydra/config.yaml').write_text(yaml.safe_dump(national))
    def bundle(directory,name,cfg):
        directory.mkdir(parents=True)
        path=directory/'joint.yaml';path.write_text(yaml.safe_dump(cfg))
        (directory/'bundle.json').write_text(json.dumps({'runs':[dict(name=name,config_path=path.name,
            config_sha256=hashlib.sha256(path.read_bytes()).hexdigest())]}))
    joint=dict(seed=42,supervision_factorial={'regime':'J'},dapt_ckpt=str(checkpoint),
               paths={'vocabulary':local['paths']['vocab']},training={'encoder_lr_multiplier':.05},cohorts={})
    source=tmp_path/'local_bundle';bundle(source,'seed42/L/J_all_diseases_all_outcomes',joint)
    njoint=copy.deepcopy(joint);njoint['paths']['vocabulary']=national['paths']['vocab']
    bundle(root/'adapted_fits','seed42/EA/J',njoint)
    monkeypatch.setattr(checkpointing,'get_saved_encoder_config',lambda h:{'hidden_size':256,'num_layers':4})
    output=tmp_path/'control';report=prepare(output,source,root,expected_patients=2)
    assert report['audit']['population_patients']==2
    assert (output/'pretraining.yaml').is_file()
    assert not (output/'pretraining/version_0').exists()
    assert prepare(output,source,root,expected_patients=2)==report
