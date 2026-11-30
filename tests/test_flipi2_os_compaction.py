import pandas as pd
from opera.run.launch_adapted_clinical_comparison import compact


def test_endpoint_switch_recompacts_flipi2_only_patient_into_os(tmp_path):
    source=tmp_path/'full.parquet'
    pd.DataFrame(dict(subject_id=['1','2','1','2'],outcome=['overall_survival']*2+['treatment_failure']*2,
                      time_days=[400.]*4,event=[0]*4,cif_365d=[.1]*4)).to_parquet(source,index=False)
    meta=pd.DataFrame(dict(subject_id=['1','2'],cohort_fine=['FL','DLBCL'],flipi2=['Low',None],ipi=[None,'Low']))
    old=[dict(outcome='overall_survival',cohorts=['DLBCL'],group_column='ipi'),
         dict(outcome='treatment_failure',cohorts=['FL'],group_column='flipi2')]
    compact(source,tmp_path/'old.parquet',old,meta)
    saved=pd.read_parquet(tmp_path/'old.parquet')
    assert set(saved.loc[saved.outcome.eq('overall_survival'),'subject_id'])=={'2'}
    patched=[{**old[1],'outcome':'overall_survival'}]
    compact(source,tmp_path/'corrected.parquet',patched,meta)
    repaired=pd.read_parquet(tmp_path/'corrected.parquet')
    assert set(repaired.subject_id)=={'1'}
    assert repaired.outcome.eq('overall_survival').all()
