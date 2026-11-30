from scripts.audit_dapt_chronology import policy_lines


def test_extracts_runtime_cutoff_and_launch_provenance_without_dumping_log():
    lines=policy_lines('some output\ntraining:\n  cutoff_date:\n    year: 2022\n    month: 1\n    day: 1\nother: setting\nRun dir: /experiment\npatient-level text not selected\n')
    assert any('year: 2022' in row['text'] for row in lines)
    assert any('Run dir:' in row['text'] for row in lines)
    assert all('patient-level' not in row['text'] for row in lines)
    assert policy_lines('cutoff_date: null\nother')==[{'line':1,'text':'cutoff_date: null'}]
