import json
from types import SimpleNamespace
import pandas as pd
import yaml
import scripts.audit_decision_curve_populations as module


def test_audit_distinguishes_stale_prepared_cohort_from_clinical_metadata(tmp_path,monkeypatch):
    meta=pd.DataFrame(dict(subject_id=[1,2],split=['held_out']*2,cohort_fine=['FL']*2,
        age_at_index=[60]*2,risk_group=['low','high']))
    path=tmp_path/'metadata.parquet';meta.to_parquet(path)
    spec=dict(id='flipi2',model='R_EA',seed=42,outcome='overall_survival',horizon_days=365,
        cohorts=['FL'],group_column='risk_group',age_column='age_at_index',group_map={'low':'Low','high':'High'},group_order=['Low','High'])
    recipe=tmp_path/'scores.yaml';recipe.write_text(yaml.safe_dump({'scores':[spec]}))
    clinical=tmp_path/'clinical';clinical.mkdir()
    pd.DataFrame([dict(score_id='flipi2',outcome='overall_survival',horizon_days=365,n_patients=2)]).to_csv(clinical/'clinical_discrimination.csv',index=False)
    (clinical/'report_manifest.json').write_text(json.dumps({'metadata_sha':'different'}))
    predictions=pd.DataFrame(dict(subject_id=['1','2'],split=['held_out']*2,cohort=['FL','DLBCL'],
        model='R_EA',seed=42,outcome='overall_survival',horizon_days=365,
        time_days=[10,400],event=[1,0],probability=[.8,.2]))
    monkeypatch.setattr(module,'selected_predictions',lambda *args:predictions)
    monkeypatch.setattr(module,'resolve_prepared',lambda **kwargs:tmp_path)
    args=SimpleNamespace(metadata=path,score_config=recipe,clinical_results=clinical,
        checkpoint_dir=tmp_path,clinical_analysis=tmp_path/'absent.yaml')
    report=module.audit(args);row=report['populations'][0]
    assert row['reference_n']==2
    assert row['current_prepared']['n_patients']==1
    assert row['using_metadata_cohorts']['n_patients']==2
    assert row['prepared_vs_metadata_cohort_disagreements']==1
    assert report['metadata_matches_final_render'] is False
    assert 'subject_id' not in json.dumps(report)
