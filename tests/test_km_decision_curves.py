import numpy as np
import pandas as pd
import pytest
from opera.evaluation.km_decision_curves import km_risk,net_benefit,index_mapping,evaluate
from opera.run.export_decision_curves import aligned_risks


def test_km_group_adjusts_for_censoring_and_rejects_competing_endpoint():
    assert km_risk([5,10,400],[0,1,0],365)[0]==pytest.approx(.5)
    with pytest.raises(ValueError,match='binary'):km_risk([5,10],[2,1],365)
    assert np.isnan(km_risk([5,10],[0,0],365)[0])


def test_decision_curve_matches_complete_data_formula_and_ties():
    t=[10,400,10,400];e=[1,0,1,0];p=[.8,.8,.2,.2]
    # At .5: one TP, one FP over four patients -> NB=0.
    assert net_benefit(t,e,p,365,[.5])[0,0]==pytest.approx(0)
    # At .1 everyone selected: .5 - .5 * .1/.9.
    assert net_benefit(t,e,p,365,[.1])[0,0]==pytest.approx(.5-.5/9)
    assert net_benefit(t,e,[0]*4,365,[.5])[0,0]==0


def test_zero_weight_bootstrap_patients_do_not_supply_followup_support():
    assert np.isnan(km_risk([10,400],[0,0],365,[[1,0]])[0])
    value=net_benefit([10,400],[0,0],[.8,.2],365,[.5],[[0,2]])[0,0]
    assert value==0


def test_training_mapping_is_observed_category_km_not_test_mapping():
    train=pd.DataFrame(dict(index_value=['low']*3+['high']*3,time_days=[5,10,400,10,20,400],event=[0,1,0,1,1,0]))
    mapped=index_mapping(train,365).set_index('index_value')
    assert mapped.loc['low','risk']==pytest.approx(.5)
    assert mapped.loc['high','risk']==pytest.approx(2/3)


def test_identical_strategies_have_zero_paired_interval_and_deterministic_bootstrap():
    frame=pd.DataFrame(dict(time_days=[5]*10+[400]*10,event=[1]*10+[0]*10))
    risk=np.array([.8]*10+[.2]*10)
    a,b=evaluate(frame,{'R_EA':risk,'J_EA':risk},365,[.1,.5],n_boot=40,batch=8)
    diff=b.loc[b.comparator.eq('J_EA')]
    assert np.all(diff[['gain','lower','upper']].to_numpy()==0)
    aa,bb=evaluate(frame,{'R_EA':risk,'J_EA':risk},365,[.1,.5],n_boot=40,batch=8)
    pd.testing.assert_frame_equal(b,bb)
    assert set(a.strategy)=={'R_EA','J_EA','treat_all','treat_none'}


def test_missing_comparator_never_shrinks_full_population():
    base=pd.DataFrame(dict(subject_id=['a','b'],time_days=[10,400],event=[1,0]))
    primary=base.assign(model='R_EA',probability=[.8,.2])
    tabular=base.iloc[:1].assign(model='X',probability=.9)
    risks,gaps=aligned_risks(base,pd.concat([primary,tabular]))
    assert len(risks['R_EA'])==2 and 'X' not in risks
    assert next(r for r in gaps if r['strategy']=='X')['missing_patients']==1


def test_exporter_keeps_full_population_and_packages_only_aggregates(tmp_path,monkeypatch):
    import json
    import yaml
    from zipfile import ZipFile
    import opera.run.export_outcome_rates_by_year as labels_module
    from opera.run.export_decision_curves import run
    ids=[str(i) for i in range(20)]
    meta=pd.DataFrame(dict(subject_id=ids,split=['train']*10+['held_out']*10,
        cohort_fine=['DLBCL']*20,age_at_index=[60]*20,risk_group=['low']*5+['high']*5+['low']*5+['high']*5))
    metapath=tmp_path/'metadata.parquet';meta.to_parquet(metapath)
    def frozen(*args):
        for endpoint in ['overall_survival','treatment_failure']:
            yield pd.DataFrame(dict(subject_id=ids,outcome=[endpoint]*20,
                time_days=([100]*5+[900]*5)*2,event=([1]*5+[0]*5)*2))
    monkeypatch.setattr(labels_module,'frozen_outcomes',frozen)
    prepared=tmp_path/'prepared';prepared.mkdir();parts=[]
    for endpoint,horizon in [('overall_survival',365),('treatment_failure',730)]:
        for model in ['R_EA','J_EA']:
            parts.append(pd.DataFrame(dict(subject_id=ids[10:],model=model,split='held_out',seed=42,
                cohort='DLBCL',outcome=endpoint,horizon_days=horizon,probability=[.7]*5+[.2]*5,
                time_days=[100]*5+[900]*5,event=[1]*5+[0]*5)))
    pd.concat(parts).to_parquet(prepared/'part.parquet',index=False)
    (prepared/'prepared.json').write_text(json.dumps({'parts':['part.parquet']}))
    spec=dict(id='index_os',model='R_EA',seed=42,outcome='overall_survival',horizon_days=365,
              cohorts=['DLBCL'],group_column='risk_group',age_column='age_at_index',
              group_map={'low':'Low','high':'High'},group_order=['Low','High'])
    recipe=tmp_path/'scores.yaml';recipe.write_text(yaml.safe_dump({'scores':[spec]}))
    clinical=tmp_path/'clinical';clinical.mkdir()
    pd.DataFrame([dict(score_id='index_os',outcome='overall_survival',horizon_days=365,n_patients=10)]).to_csv(clinical/'matched_risk_and_auc.csv',index=False)
    output=tmp_path/'out';run(prepared,metapath,recipe,clinical,output,n_boot=10)
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status']=='complete_with_gaps'
    curves=pd.read_csv(output/'decision_curves.csv')
    assert curves.n.eq(10).all() and 'clinical_index' in set(curves.strategy)
    assert any(r.get('strategy')=='X' for r in manifest['gaps'])
    with ZipFile(output/'download_decision_curves.zip') as z:
        assert not any('INTERNAL' in name for name in z.namelist())
        assert 'subject_id' not in z.read('decision_curves.csv').decode().splitlines()[0]


def test_clinical_reference_accepts_actual_server_filename(tmp_path):
    from opera.run.export_decision_curves import clinical_reference
    frame=pd.DataFrame([dict(score_id='ipi',outcome='overall_survival',horizon_days=365,n_patients=100)])
    path=tmp_path/'clinical_discrimination.csv';frame.to_csv(path,index=False)
    loaded,selected=clinical_reference(tmp_path)
    pd.testing.assert_frame_equal(loaded,frame)
    assert selected==path
    assert clinical_reference(path)[1]==path
    with pytest.raises(FileNotFoundError,match='clinical_discrimination'):
        clinical_reference(tmp_path/'absent')


def test_prepared_reader_retains_unflagged_neural_rows_and_removes_only_true_placeholders(tmp_path):
    import json
    from opera.run.export_decision_curves import selected_predictions
    frame=pd.DataFrame(dict(subject_id=['1','2','3'],model=['R_EA','R_EA','X'],seed=42,
        split='held_out',cohort='DLBCL',outcome='overall_survival',horizon_days=365,
        probability=[.2,.3,0],time_days=[400,400,100],event=[0,0,0],
        prediction_absent_zero_weight=[None,False,True]))
    frame.to_parquet(tmp_path/'part.parquet',index=False)
    (tmp_path/'prepared.json').write_text(json.dumps({'parts':['part.parquet']}))
    selected=selected_predictions(tmp_path,{('overall_survival',365)})
    assert set(selected.subject_id)=={'1','2'}


def test_flipi2_only_reference_repair_preserves_other_populations_and_endpoints(tmp_path):
    from opera.run.export_decision_curves import reference_override
    source=pd.DataFrame([dict(score_id='flipi2_all_subtypes_native',outcome='overall_survival',horizon_days=365,n_patients=310),
                         dict(score_id='ipi',outcome='overall_survival',horizon_days=365,n_patients=100)])
    patch=source.iloc[:1].copy();patch['n_patients']=311
    path=tmp_path/'repair.csv';patch.to_csv(path,index=False)
    result=reference_override(source,path)
    assert result.n_patients.tolist()==[311,100]
    assert source.n_patients.tolist()==[310,100]
    patch['horizon_days']=730;patch.to_csv(path,index=False)
    with pytest.raises(ValueError,match='endpoint/horizon'):reference_override(source,path)


def test_resume_migration_reuses_completed_populations_but_never_changed_estimator_or_cached_flipi2():
    from opera.run.export_decision_curves import verify_resume_intent,PRE_FLIPI2_REPAIR_SHA
    old=dict(implementation_sha256=PRE_FLIPI2_REPAIR_SHA,metadata_sha256='same',km_implementation_sha256='same')
    new={**old,'implementation_sha256':'new','reference_override_sha256':'repair'}
    verify_resume_intent(old,new,False)
    with pytest.raises(ValueError):verify_resume_intent(old,new,True)
    with pytest.raises(ValueError):verify_resume_intent(old,{**new,'km_implementation_sha256':'changed'},False)
    with pytest.raises(ValueError):verify_resume_intent(old,{**new,'metadata_sha256':'changed'},False)
