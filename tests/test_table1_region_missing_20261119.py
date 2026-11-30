import pandas as pd
import pytest
from opera.run.format_table1_release import region_rows_with_missing, _category_label, pooled_table_latex
from opera.functional.table1_release import release_table
from opera.visualization.paper_taxonomy import NO_ROUTINE_INDEX


def test_region_missing_row_and_all_patient_denominator():
    source = pd.DataFrame([dict(variable='predominant_region', category='East', count=60),
                           dict(variable='predominant_region', category='West', count=30)])
    for key, value in dict(cohort_level='all', cohort='all', split='Overall', kind='categorical',
                           characteristic='Region', n_total=100, n_observed=90, n_missing=10).items():
        source[key] = value
    result = region_rows_with_missing(source)
    assert result['count'].sum() == 100
    assert result.percent.sum() == 100
    assert result.loc[result.category.eq('Not recorded'), 'count'].iloc[0] == 10
    assert result.loc[result.category.eq('East'), 'display'].iloc[0] == '60 (60.0%)'
    pd.testing.assert_frame_equal(region_rows_with_missing(result), result)
    assert _category_label('predominant_region', 'Not recorded') == 'Missing'
    broken = source.copy(); broken.loc[0, 'count'] = 61
    with pytest.raises(ValueError, match='reconcile'):
        region_rows_with_missing(broken)


def test_aitl_annotation_does_not_change_locked_stratum():
    from opera.run.format_table1_release import _disease_rows
    assert 'AITL' not in NO_ROUTINE_INDEX
    frame = pd.DataFrame([dict(variable='cohort_fine', category='AITL', split='Overall', count=10)])
    rows = _disease_rows(frame, lambda rows, _: ['10', '5', '2', '3'], lambda v: True, 5, 'Disease')
    assert any('AITL' in r and r'\dagger' in r for r in rows)
